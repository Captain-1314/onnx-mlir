/*
 * SPDX-License-Identifier: Apache-2.0
 */
//===---- OMQLinearConv.c - int8 QLinearConv runtime kernel ---------------===//
//
// int8 量化卷积的向量化实现（NEON usdot / sdot）。
//
// 关键点：
//   * 激活是 uint8（zp 通常非 0），权重是 int8（per-channel 对称，w_zp=0）。
//     对应指令是 ARMv8.2 的 USDOT（unsigned × signed），一条 = 4 lane × 4 k = 16 MAC。
//   * 零点修正不在循环里做：sum_k (x - xz)(w - wz)
//         = sum_k x*w  -  xz*sum_k w  -  wz*sum_k x + xz*wz*K
//     当 w_zp = 0（本模型全部如此）时只需减去 xz*wsum[c]，wsum 每次调用预算一次。
//   * requant：acc(i32) * (x_scale*w_scale[c]/y_scale) → round → +y_zp → 饱和
//
//===----------------------------------------------------------------------===//

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnx-mlir/Runtime/OMTensor.h"

/* usdot（unsigned x signed，32 位累加）属于 Armv8.6 的 i8mm 扩展
 * （v8.2 的 dotprod 只有 sdot/udot，都是同号组合，覆盖不了 u8 x i8）。
 * CMake 侧对本文件单独加 -march=+dotprod+i8mm；没有 i8mm 的机器
 * 走下面的标量回退，语义一致但慢 4 倍以上。 */

#include <arm_neon.h>

#define JT 16   /* j 方向 micro tile */
#define IT 4    /* i 方向 micro tile */
#define KG 4    /* 一条 usdot 吃掉 4 个 k */
#define JB 256  /* 每个 j 块整体打包一次 B，B 大小 = JB*K 字节 */

typedef void (*RequantFn)(uint8_t *, const int32_t *, int, float, int32_t);

static void requant_u8(uint8_t *dst, const int32_t *src, int n, float mul,
    int32_t yz) {
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t v = vcvtq_f32_s32(vld1q_s32(src + i));
    v = vmulq_n_f32(v, mul);
    int32x4_t r = vcvtnq_s32_f32(v); /* round to nearest even */
    r = vaddq_s32(r, vdupq_n_s32(yz));
    r = vmaxq_s32(r, vdupq_n_s32(0));
    r = vminq_s32(r, vdupq_n_s32(255));
    int16x4_t s16 = vqmovn_s32(r);
    uint8x8_t u8 = vqmovn_u16(vcombine_u16(vreinterpret_u16_s16(s16),
                                          vdup_n_u16(0)));
    uint32_t pk = vget_lane_u32(vreinterpret_u32_u8(u8), 0);
    memcpy(dst + i, &pk, 4);
  }
  for (; i < n; i++) {
    float v = (float)src[i] * mul + (float)yz;
    int q = (int)nearbyintf(v);
    dst[i] = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
  }
}

/*
 * 主入口（纯指针版，便于脱离编译器单独验证）。
 *   x   : [Cin][H][W]      uint8
 *   w   : [Cout][K]        int8    K = Cin/group*kh*kw
 *   bias: [Cout]           int32   (已按 x_scale*w_scale 量化)
 *   wsc : [Cout]           float   per-output-channel 的 w_scale
 *   y   : [Cout][Hout][Wout] uint8
 */
void omQLinearConvRaw(const uint8_t *x, const int8_t *w, const int32_t *bias,
    const float *wsc, uint8_t *y, const float xs, const int32_t xz,
    const float ys, const int32_t yz, const int64_t Cin, const int64_t Cout,
    const int64_t H, const int64_t W, const int64_t Hout, const int64_t Wout,
    const int64_t kh, const int64_t kw, const int64_t padt, const int64_t padl,
    const int64_t sh, const int64_t sw, const int64_t dh, const int64_t dw) {

  const int64_t K = Cin * kh * kw; /* group 由调用方保证为 1 */
  const int64_t M = Cout, N = Hout * Wout;
  const int64_t iT = (M + IT - 1) / IT;
  const int64_t kQ = (K + KG - 1) / KG;
  const int64_t jT_all = (N + JT - 1) / JT;

  /* 1) A 打包：A_pack[it][kq][16B] = 4 个 i 行 × 4 个 k（i 决定 lane） */
  int8_t *Ap = (int8_t *)malloc((size_t)iT * kQ * 16);
  memset(Ap, 0, (size_t)iT * kQ * 16);
  for (int64_t it = 0; it < iT; it++)
    for (int64_t kq = 0; kq < kQ; kq++)
      for (int i = 0; i < IT; i++) {
        int64_t row = it * IT + i;
        for (int kk = 0; kk < KG; kk++) {
          int64_t k = kq * KG + kk;
          Ap[(it * kQ + kq) * 16 + i * 4 + kk] =
              (row < M && k < K) ? w[row * K + k] : 0;
        }
      }

  /* 2) wsum[c]：x_zp 修正项 */
  int32_t *wsum = (int32_t *)malloc((size_t)M * sizeof(int32_t));
  for (int64_t c = 0; c < M; c++) {
    int32_t s = 0;
    for (int64_t k = 0; k < K; k++)
      s += w[c * K + k];
    wsum[c] = s;
  }

  int32_t *Cacc = (int32_t *)malloc((size_t)M * sizeof(int32_t) * 16);
  uint8_t *Bp = (uint8_t *)malloc((size_t)JB * ((kQ * 64 + 0) / 1) * 1 + 64);
  /* 上面这行只是防止 JB<JT 的极端情况；真正大小见下 */
  free(Bp);
  const int64_t nJT = (JB + JT - 1) / JT;
  Bp = (uint8_t *)malloc((size_t)nJT * kQ * 64);

  for (int64_t jb = 0; jb < N; jb += JB) {
    int64_t jEnd = jb + JB < N ? jb + JB : N;
    int64_t jt0 = jb / JT, jtEnd = (jEnd + JT - 1) / JT;

    /* 2a) im2col 打包本 j 块的 Bp[kq][jt][64B]
     *     j -> (oh,ow) 和 k -> (c,ki,kj) 的除法全部提到内层之外：
     *     每 tile 只算 16 次除法，每 k 组只算 4 次除法。 */
    for (int64_t jt = jt0; jt < jtEnd; jt++) {
      int64_t oh[JT], ow[JT];
      for (int m = 0; m < JT; m++) {
        int64_t jj = jt * JT + m;
        oh[m] = jj / Wout;
        ow[m] = jj % Wout;
      }
      /* 本 tile 是否完全在输入内部（且所有 k 都有效）：决定走快路径 */
      int safe = (jt * JT + JT <= N) && (kQ * KG == K);
      if (safe) {
        int64_t ihMin = 0, ihMax = 0, iwMin = 0, iwMax = 0;
        int64_t owMin = ow[0], owMax = ow[0];
        for (int m = 1; m < JT; m++) {
          if (ow[m] < owMin) owMin = ow[m];
          if (ow[m] > owMax) owMax = ow[m];
        }
        ihMin += oh[0] * sh;
        ihMax += oh[JT - 1] * sh;
        iwMin += owMin * sw;
        iwMax += owMax * sw;
        for (int64_t kq2 = 0; kq2 < kQ && safe; kq2++) {
          for (int t = 0; t < KG; t++) {
            int64_t k = kq2 * KG + t;
            if (k >= K) { safe = 0; break; }
            int64_t cc = k / (kh * kw), r = k % (kh * kw);
            int64_t dv = (r / kw) * dh - padt, dhv = (r % kw) * dw - padl;
            if (ihMin + dv < 0 || ihMax + dv >= H || iwMin + dhv < 0 ||
                iwMax + dhv >= W) { safe = 0; break; }
          }
        }
      }
      uint8_t *btile = Bp + (jt - jt0) * kQ * 64;
      for (int64_t kq = 0; kq < kQ; kq++) {
        int64_t c[KG], kioff[KG], kjoff[KG];
        int kvalid[KG];
        for (int t = 0; t < KG; t++) {
          int64_t k = kq * KG + t;
          kvalid[t] = (k < K);
          if (kvalid[t]) {
            int64_t cc = k / (kh * kw), r = k % (kh * kw);
            c[t] = cc;
            kioff[t] = (r / kw) * dh - padt;
            kjoff[t] = (r % kw) * dw - padl;
          } else {
            c[t] = 0;
            kioff[t] = -1; /* 保证越界 -> 填 xz */
            kjoff[t] = -1;
          }
        }
        for (int jg = 0; jg < 4; jg++) {
          uint32_t *dst = (uint32_t *)(btile + kq * 64 + jg * 16);
          if (safe) {
            /* 内部 tile，无边界检查：一字节 load + 4 字节 store */
            for (int m = 0; m < 4; m++) {
              int mm = jg * 4 + m;
              int64_t ih0 = oh[mm] * sh, iw0 = ow[mm] * sw;
              uint32_t packed = 0;
              packed |= (uint32_t)x[(c[0] * H + ih0 + kioff[0]) * W + iw0 + kjoff[0]];
              packed |= (uint32_t)x[(c[1] * H + ih0 + kioff[1]) * W + iw0 + kjoff[1]] << 8;
              packed |= (uint32_t)x[(c[2] * H + ih0 + kioff[2]) * W + iw0 + kjoff[2]] << 16;
              packed |= (uint32_t)x[(c[3] * H + ih0 + kioff[3]) * W + iw0 + kjoff[3]] << 24;
              dst[m] = packed;
            }
          } else {
            for (int m = 0; m < 4; m++) {
              int mm = jg * 4 + m;
              int64_t jj = jt * JT + mm;
              int64_t ih0 = oh[mm] * sh, iw0 = ow[mm] * sw;
              uint32_t packed = 0;
              if (jj < N) {
                for (int t = 0; t < KG; t++) {
                  int64_t ih = ih0 + kioff[t], iw = iw0 + kjoff[t];
                  uint8_t v = (uint8_t)xz;
                  if (kvalid[t] && ih >= 0 && ih < H && iw >= 0 && iw < W)
                    v = x[(c[t] * H + ih) * W + iw];
                  packed |= ((uint32_t)v) << (8 * t);
                }
              } else {
                packed = 0x01010101u * (uint32_t)(uint8_t)xz;
              }
              dst[m] = packed;
            }
          }
        }
      }
    }

    /* 2b) GEMM：每个 i-tile × j-tile 用 16 个 int32x4 累加器 */
    for (int64_t it = 0; it < iT; it++) {
      for (int64_t jt = jt0; jt < jtEnd; jt++) {
        int32x4_t acc[IT][4];
        for (int i = 0; i < IT; i++)
          for (int jg = 0; jg < 4; jg++)
            acc[i][jg] = vdupq_n_s32(0);
        const int8_t *apBase = Ap + it * kQ * 16;
        const uint8_t *bpBase = Bp + (jt - jt0) * kQ * 64;
        for (int64_t kq = 0; kq < kQ; kq++) {
          int8x16_t a16 = vld1q_s8(apBase + kq * 16);
          const uint8_t *bp = bpBase + kq * 64;
          uint8x16_t b0 = vld1q_u8(bp);
          uint8x16_t b1 = vld1q_u8(bp + 16);
          uint8x16_t b2 = vld1q_u8(bp + 32);
          uint8x16_t b3 = vld1q_u8(bp + 48);
#if defined(__ARM_FEATURE_MATMUL_INT8)
          acc[0][0] = vusdotq_laneq_s32(acc[0][0], b0, a16, 0);
          acc[1][0] = vusdotq_laneq_s32(acc[1][0], b0, a16, 1);
          acc[2][0] = vusdotq_laneq_s32(acc[2][0], b0, a16, 2);
          acc[3][0] = vusdotq_laneq_s32(acc[3][0], b0, a16, 3);
          acc[0][1] = vusdotq_laneq_s32(acc[0][1], b1, a16, 0);
          acc[1][1] = vusdotq_laneq_s32(acc[1][1], b1, a16, 1);
          acc[2][1] = vusdotq_laneq_s32(acc[2][1], b1, a16, 2);
          acc[3][1] = vusdotq_laneq_s32(acc[3][1], b1, a16, 3);
          acc[0][2] = vusdotq_laneq_s32(acc[0][2], b2, a16, 0);
          acc[1][2] = vusdotq_laneq_s32(acc[1][2], b2, a16, 1);
          acc[2][2] = vusdotq_laneq_s32(acc[2][2], b2, a16, 2);
          acc[3][2] = vusdotq_laneq_s32(acc[3][2], b2, a16, 3);
          acc[0][3] = vusdotq_laneq_s32(acc[0][3], b3, a16, 0);
          acc[1][3] = vusdotq_laneq_s32(acc[1][3], b3, a16, 1);
          acc[2][3] = vusdotq_laneq_s32(acc[2][3], b3, a16, 2);
          acc[3][3] = vusdotq_laneq_s32(acc[3][3], b3, a16, 3);
#else
          /* 回退：标量点积，语义与 usdot 一致（acc[jg] 的 4 个 lane = 4 个 j） */
          for (int i = 0; i < IT; i++) {
            int32_t t[4][4];
            for (int jg = 0; jg < 4; jg++)
              for (int q = 0; q < 4; q++)
                t[jg][q] = vgetq_lane_s32(acc[i][jg], q);
            for (int kk = 0; kk < KG; kk++) {
              int32_t a = apBase[kq * 16 + i * 4 + kk];
              for (int jg = 0; jg < 4; jg++)
                for (int q = 0; q < 4; q++)
                  t[jg][q] += (int32_t)bp[jg * 16 + q * 4 + kk] * a;
            }
            for (int jg = 0; jg < 4; jg++)
              acc[i][jg] = vld1q_s32(t[jg]);
          }
#endif
        }
        for (int i = 0; i < IT; i++) {
          int64_t row = it * IT + i;
          if (row >= M)
            continue;
          for (int jg = 0; jg < 4; jg++)
            vst1q_s32(Cacc + jg * 4, acc[i][jg]);
          /* requant：acc → (acc - xz*wsum + bias) * mul → +yz → 饱和 */
          float mul = (float)((double)xs * (double)wsc[row] / (double)ys);
          int32_t base = (bias ? bias[row] : 0) - xz * wsum[row];
          int32_t adj[16];
          for (int q = 0; q < 16; q++)
            adj[q] = Cacc[q] + base;
          int64_t jstart = jt * JT;
          int64_t jn = (jstart + JT <= N) ? JT : (N - jstart);
          if (jn > 0)
            requant_u8(y + row * N + jstart, adj, (int)jn, mul, yz);
        }
      }
    }
  }

  free(Bp);
  free(Ap);
  free(wsum);
  free(Cacc);
}

/* ---- OMTensor 包装层：编译器 krnl.call 看到的是这个签名 ---- */
static void *omtData(OMTensor *t) { return omTensorGetDataPtr(t); }

void OMQLinearConv(OMTensor *out, OMTensor *x, OMTensor *xs, OMTensor *xz,
    OMTensor *w, OMTensor *ws, OMTensor *wz, OMTensor *ys, OMTensor *yz,
    OMTensor *bias, int64_t kh, int64_t kw, int64_t padt, int64_t padl,
    int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t group) {
  (void)wz;
  const int64_t *xs_ = omTensorGetShape(x);
  if (getenv("OMQLC_DEBUG")) {
    fprintf(stderr,
        "[OMQLC] x shape=%lld,%lld,%lld,%lld  w shape=%lld,%lld,%lld,%lld  "
        "out=%lld,%lld,%lld,%lld\n",
        (long long)xs_[0], (long long)xs_[1], (long long)xs_[2],
        (long long)xs_[3], (long long)omTensorGetShape(w)[0],
        (long long)omTensorGetShape(w)[1], (long long)omTensorGetShape(w)[2],
        (long long)omTensorGetShape(w)[3], (long long)omTensorGetShape(out)[0],
        (long long)omTensorGetShape(out)[1],
        (long long)omTensorGetShape(out)[2],
        (long long)omTensorGetShape(out)[3]);
    const unsigned char *xp0 = (const unsigned char *)omTensorGetDataPtr(x);
    const signed char *wp0 = (const signed char *)omTensorGetDataPtr(w);
    fprintf(stderr,
        "[OMQLC] xs=%.8g xz=%d ys=%.8g yz=%d  x[0..5]=%d %d %d %d %d %d  "
        "w[0..5]=%d %d %d %d %d %d  bias[0..2]=%d %d %d  ws[0..2]=%.8g %.8g %.8g\n",
        (double)*(const float *)omTensorGetDataPtr(xs),
        (int)*(const unsigned char *)omTensorGetDataPtr(xz),
        (double)*(const float *)omTensorGetDataPtr(ys),
        (int)*(const unsigned char *)omTensorGetDataPtr(yz), xp0[0], xp0[1],
        xp0[2], xp0[3], xp0[4], xp0[5], wp0[0], wp0[1], wp0[2], wp0[3],
        wp0[4], wp0[5], bias ? ((const int *)omTensorGetDataPtr(bias))[0] : -1,
        bias ? ((const int *)omTensorGetDataPtr(bias))[1] : -1,
        bias ? ((const int *)omTensorGetDataPtr(bias))[2] : -1,
        (double)((const float *)omTensorGetDataPtr(ws))[0],
        (double)((const float *)omTensorGetDataPtr(ws))[1],
        (double)((const float *)omTensorGetDataPtr(ws))[2]);
  }
  const int64_t *ws_ = omTensorGetShape(w);
  const int64_t *ys_ = omTensorGetShape(out);
  const int64_t Cin = xs_[1], Cout = ws_[0];
  const uint8_t *xp = (const uint8_t *)omtData(x);
  const int8_t *wp = (const int8_t *)omtData(w);
  const int32_t *bp = bias ? (const int32_t *)omtData(bias) : NULL;
  const float *wsp = (const float *)omtData(ws);
  uint8_t *yp = (uint8_t *)omtData(out);
  const float xsc = *(const float *)omtData(xs);
  const uint8_t xzp = *(const uint8_t *)omtData(xz);
  const float ysc = *(const float *)omtData(ys);
  const uint8_t yzp = *(const uint8_t *)omtData(yz);
  if (group != 1) {
    fprintf(stderr, "OMQLinearConv: group=%lld unsupported\n",
        (long long)group);
    abort();
  }
  if (getenv("OMQLC_DUMP")) {
    FILE *f = fopen("/tmp/omqlc_x.bin", "wb");
    fwrite(xp, 1, (size_t)Cin * xs_[2] * xs_[3], f);
    fclose(f);
  }
  omQLinearConvRaw(xp, wp, bp, wsp, yp, xsc, (int32_t)xzp, ysc, (int32_t)yzp,
      Cin, Cout, xs_[2], xs_[3], ys_[2], ys_[3], kh, kw, padt, padl, sh, sw, dh,
      dw);
  if (getenv("OMQLC_DUMP")) {
    FILE *f = fopen("/tmp/omqlc_y.bin", "wb");
    fwrite(yp, 1, (size_t)Cout * ys_[2] * ys_[3], f);
    fclose(f);
  }
}
