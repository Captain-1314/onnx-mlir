/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------- QLinearConv.cpp - Lowering QLinearConv Op --------------------===//
//
// 把 onnx.QLinearConv 直接降级成对 runtime 内核 OMQLinearConv 的调用。
//
// 为什么不在 MLIR 里展开成 im2col + matmul：
//   int8 的核心指令是 ARMv8.2 的 USDOT/SDOT（一条 = 16 个 int8 MAC），
//   而 MLIR vector dialect 没有对应的 intrinsic，用 vector.contract 只能退化成
//   i8 乘加，性能比 f16 还差。所以把 im2col 打包 + usdot 微内核 + requant
//   放进入 runtime 库（src/Runtime/OMQLinearConv.c），编译器只负责形状/分配/调用。
//
//===----------------------------------------------------------------------===//

#include "src/Conversion/ONNXToKrnl/ONNXToKrnlCommon.hpp"
#include "src/Dialect/Krnl/DialectBuilder.hpp"
#include "src/Dialect/Krnl/KrnlHelper.hpp"
#include "src/Dialect/Mlir/DialectBuilder.hpp"
#include "src/Dialect/Mlir/IndexExpr.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"

using namespace mlir;

namespace onnx_mlir {

struct ONNXQLinearConvOpLowering
    : public OpConversionPattern<ONNXQLinearConvOp> {
  ONNXQLinearConvOpLowering(TypeConverter &typeConverter, MLIRContext *ctx)
      : OpConversionPattern(typeConverter, ctx) {}

  LogicalResult matchAndRewrite(ONNXQLinearConvOp qlcOp,
      ONNXQLinearConvOpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const final {
    using LocalDialectBuilder = MultiDialectBuilder<IndexExprBuilderForKrnl,
        KrnlBuilder, MemRefBuilder, MathBuilder>;
    Operation *op = qlcOp.getOperation();
    Location loc = ONNXLoc<ONNXQLinearConvOp>(op);
    LocalDialectBuilder create(rewriter, loc);

    Value X = adaptor.getX();
    Value xScale = adaptor.getXScale();
    Value xZeroPoint = adaptor.getXZeroPoint();
    Value W = adaptor.getW();
    Value wScale = adaptor.getWScale();
    Value wZeroPoint = adaptor.getWZeroPoint();
    Value yScale = adaptor.getYScale();
    Value yZeroPoint = adaptor.getYZeroPoint();
    Value B = adaptor.getB();

    // 只支持本模型用到的形态：group=1、有 bias、激活 u8、权重 i8。
    if (qlcOp.getGroup() != 1)
      return op->emitError("QLinearConv: only group=1 supported"), failure();
    if (mlir::isa<NoneType>(B.getType()))
      return op->emitError("QLinearConv: bias is required"), failure();

    auto xTy = mlir::dyn_cast<RankedTensorType>(qlcOp.getX().getType());
    auto wTy = mlir::dyn_cast<RankedTensorType>(qlcOp.getW().getType());
    auto yTy = mlir::dyn_cast<RankedTensorType>(qlcOp.getY().getType());
    if (!xTy || !wTy || !yTy || !xTy.hasStaticShape() || !wTy.hasStaticShape())
      return op->emitError("QLinearConv: dynamic shape unsupported"), failure();

    auto xElemTy = mlir::cast<MemRefType>(X.getType()).getElementType();
    auto wElemTy = mlir::cast<MemRefType>(W.getType()).getElementType();
    if (!xElemTy.isUnsignedInteger(8) || !wElemTy.isInteger(8))
      return op->emitError("QLinearConv: expect ui8 activation and i8 weight"),
          failure();

    // 形状：X[1,C,H,W], W[Cout,C/g,kh,kw]
    auto xShape = xTy.getShape();
    auto wShape = wTy.getShape();
    int64_t Cin = xShape[1], H = xShape[2], Wd = xShape[3];
    int64_t Cout = wShape[0];
    int64_t kh = wShape[2], kw = wShape[3];

    auto intsOf = [](std::optional<ArrayAttr> a, SmallVector<int64_t, 4> def) {
      SmallVector<int64_t, 4> r = def;
      if (a)
        for (size_t i = 0; i < a->size() && i < r.size(); i++)
          r[i] = mlir::cast<IntegerAttr>((*a)[i]).getInt();
      return r;
    };
    SmallVector<int64_t, 4> kernel = intsOf(qlcOp.getKernelShape(), {kh, kw});
    SmallVector<int64_t, 4> pads = intsOf(qlcOp.getPads(), {0, 0, 0, 0});
    SmallVector<int64_t, 4> strides = intsOf(qlcOp.getStrides(), {1, 1});
    SmallVector<int64_t, 4> dils = intsOf(qlcOp.getDilations(), {1, 1});

    int64_t Hout = (H + pads[0] + pads[2] - dils[0] * (kernel[0] - 1) - 1) /
                       strides[0] + 1;
    int64_t Wout = (Wd + pads[1] + pads[3] - dils[1] * (kernel[1] - 1) - 1) /
                       strides[1] + 1;

    // 输出 alloc
    auto yElemTy = mlir::cast<MemRefType>(
        typeConverter->convertType(yTy)).getElementType();
    MemRefType yMemRefTy =
        MemRefType::get({xShape[0], Cout, Hout, Wout}, yElemTy);
    Value alloc = create.mem.alignedAlloc(yMemRefTy); // 静态 shape，无需 dims

    // 参数顺序：out, x, xs, xz, w, ws, wz, ys, yz, bias，再跟 9 个几何属性。
    // krnl.call 的 Attribute 按名字字典序下发，所以这里靠 a_/b_/... 前缀固定顺序。
    auto callOp = KrnlCallOp::create(rewriter, loc, "OMQLinearConv",
        /*numOfOutput=*/static_cast<int64_t>(1),
        ValueRange{alloc, X, xScale, xZeroPoint, W, wScale, wZeroPoint, yScale,
            yZeroPoint, B});
    callOp->setAttr("a_kh", rewriter.getI64IntegerAttr(kernel[0]));
    callOp->setAttr("b_kw", rewriter.getI64IntegerAttr(kernel[1]));
    callOp->setAttr("c_padt", rewriter.getI64IntegerAttr(pads[0]));
    callOp->setAttr("d_padl", rewriter.getI64IntegerAttr(pads[1]));
    callOp->setAttr("e_sh", rewriter.getI64IntegerAttr(strides[0]));
    callOp->setAttr("f_sw", rewriter.getI64IntegerAttr(strides[1]));
    callOp->setAttr("g_dh", rewriter.getI64IntegerAttr(dils[0]));
    callOp->setAttr("h_dw", rewriter.getI64IntegerAttr(dils[1]));
    callOp->setAttr("i_group", rewriter.getI64IntegerAttr(1));

    rewriter.replaceOp(op, alloc);
    onnxToKrnlSimdReport(op);
    return success();
  }
};

void populateLoweringONNXQLinearConvOpPattern(
    RewritePatternSet &patterns, TypeConverter &typeConverter, MLIRContext *ctx) {
  patterns.insert<ONNXQLinearConvOpLowering>(typeConverter, ctx);
}

} // namespace onnx_mlir
