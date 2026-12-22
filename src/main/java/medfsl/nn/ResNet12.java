package medfsl.nn;

import medfsl.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * 轻量 ResNet12（小样本领域常用骨干）。
 * 结构：stem(3x3 conv-bn-relu) → 4 个 stage（stage 之间 maxpool 2x2），
 *       每个 stage 含若干 BasicBlock（conv-bn-relu-conv-bn + 残差），
 *       末端 GAP → 全连接。特征维度 = 最后 stage 宽度。
 */
public final class ResNet12 {
    public final int[] widths;
    public final int[] blocksPerStage;
    public final int inH, inW;
    public final Conv2d stem;
    public final BatchNorm stemBn;
    public final Ops.ReLU stemRelu = new Ops.ReLU();
    private final Block[][] blocks;
    private final Ops.MaxPool2d[] pools;
    public final Ops.GlobalAvgPool gap = new Ops.GlobalAvgPool();
    public final Ops.Linear fc;
    public boolean train = true;

    public float[] inMean = {0.5f, 0.5f, 0.5f};
    public float[] inStd = {0.5f, 0.5f, 0.5f};

    public ResNet12(int inCh, int inH, int inW, int[] widths, int[] blocksPerStage, int nClasses, long seed) {
        this.widths = widths.clone();
        this.blocksPerStage = blocksPerStage.clone();
        this.inH = inH; this.inW = inW;
        this.stem = new Conv2d(inCh, widths[0], 3, 1, 1, seed + 11);
        this.stemBn = new BatchNorm(widths[0]);
        this.blocks = new Block[widths.length][];
        this.pools = new Ops.MaxPool2d[widths.length - 1];
        int prev = widths[0];
        long sd = seed + 100;
        for (int stage = 0; stage < widths.length; stage++) {
            if (stage > 0) pools[stage - 1] = new Ops.MaxPool2d();
            blocks[stage] = new Block[blocksPerStage[stage]];
            for (int i = 0; i < blocksPerStage[stage]; i++) {
                blocks[stage][i] = new Block(prev, widths[stage], sd += 37);
                prev = widths[stage];
            }
        }
        this.fc = new Ops.Linear(widths[widths.length - 1], nClasses, sd + 5, 0.02);
    }

    public Tensor forward(Tensor x) {
        Tensor h = features(x);
        return fc.forward(h);
    }

    /** 只到 GAP 的特征（N x D）。 */
    public Tensor features(Tensor x) {
        Tensor h = stem.forward(x);
        h = stemBn.forward(h);
        h = stemRelu.forward(h);
        for (int stage = 0; stage < widths.length; stage++) {
            if (stage > 0) h = pools[stage - 1].forward(h);
            for (Block b : blocks[stage]) h = b.forward(h);
        }
        return gap.forward(h);
    }

    public Tensor backward(Tensor dLogits) {
        Tensor d = fc.backward(dLogits);
        d = gap.backward(d);
        for (int stage = widths.length - 1; stage >= 0; stage--) {
            Block[] bs = blocks[stage];
            for (int i = bs.length - 1; i >= 0; i--) d = bs[i].backward(d);
            if (stage > 0) d = pools[stage - 1].backward(d);
        }
        d = stemRelu.backward(d);
        d = stemBn.backward(d);
        return stem.backward(d);
    }

    /** 特征层反向（当 loss 直接作用于 GAP 特征时使用）。 */
    public Tensor backwardFromFeatures(Tensor dFeat) {
        Tensor d = gap.backward(dFeat);
        for (int stage = widths.length - 1; stage >= 0; stage--) {
            Block[] bs = blocks[stage];
            for (int i = bs.length - 1; i >= 0; i--) d = bs[i].backward(d);
            if (stage > 0) d = pools[stage - 1].backward(d);
        }
        d = stemRelu.backward(d);
        d = stemBn.backward(d);
        return stem.backward(d);
    }

    public List<Param> params() {
        List<Param> ps = new ArrayList<>();
        ps.add(stem.w); ps.add(stem.b);
        ps.add(stemBn.gamma); ps.add(stemBn.beta);
        for (Block[] bs : blocks) for (Block b : bs) b.collect(ps);
        ps.add(fc.w); ps.add(fc.b);
        return ps;
    }

    public int paramCount() {
        int n = 0;
        for (Param p : params()) n += p.size();
        return n;
    }

    public void zeroGrad() { for (Param p : params()) p.zeroGrad(); }

    /** 所有 BatchNorm 模块（用于保存/恢复滑动统计量）。 */
    public List<BatchNorm> batchNorms() {
        List<BatchNorm> l = new ArrayList<>();
        l.add(stemBn);
        for (Block[] bs : blocks) for (Block b : bs) {
            l.add(b.b1); l.add(b.b2);
            if (b.scb != null) l.add(b.scb);
        }
        return l;
    }

    public void setTrain(boolean t) {
        train = t;
        stemBn.train = t;
        for (Block[] bs : blocks) for (Block b : bs) b.setTrain(t);
    }

    public int featureDim() { return fc.inDim(); }

    /** 基础残差块。 */
    static final class Block {
        final Conv2d c1, c2, sc;
        final BatchNorm b1, b2, scb;
        final Ops.ReLU r1 = new Ops.ReLU(), r2 = new Ops.ReLU();

        Block(int cin, int cout, long seed) {
            c1 = new Conv2d(cin, cout, 3, 1, 1, seed);
            b1 = new BatchNorm(cout);
            c2 = new Conv2d(cout, cout, 3, 1, 1, seed + 7);
            b2 = new BatchNorm(cout);
            if (cin != cout) {
                sc = new Conv2d(cin, cout, 1, 1, 0, seed + 13);
                scb = new BatchNorm(cout);
            } else { sc = null; scb = null; }
        }

        void setTrain(boolean t) {
            b1.train = t; b2.train = t;
            if (scb != null) scb.train = t;
        }

        Tensor forward(Tensor x) {
            Tensor h = b1.forward(c1.forward(x));
            h = r1.forward(h);
            h = b2.forward(c2.forward(h));
            Tensor s = (sc != null) ? scb.forward(sc.forward(x)) : x;
            return r2.forward(Tensors.add(h, s));
        }

        Tensor backward(Tensor dy) {
            Tensor d = r2.backward(dy);
            Tensor dh = c2.backward(b2.backward(d));
            dh = r1.backward(dh);
            dh = c1.backward(b1.backward(dh));
            if (sc != null) return Tensors.add(dh, sc.backward(scb.backward(d)));
            return Tensors.add(dh, d);
        }

        void collect(List<Param> ps) {
            ps.add(c1.w); ps.add(c1.b); ps.add(b1.gamma); ps.add(b1.beta);
            ps.add(c2.w); ps.add(c2.b); ps.add(b2.gamma); ps.add(b2.beta);
            if (sc != null) { ps.add(sc.w); ps.add(sc.b); ps.add(scb.gamma); ps.add(scb.beta); }
        }
    }
}
