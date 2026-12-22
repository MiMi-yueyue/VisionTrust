package medfsl.nn;

import medfsl.tensor.Tensor;

/** 张量级小工具：逐元素加、缩放、拼接。 */
public final class Tensors {
    private Tensors() {}

    public static Tensor add(Tensor a, Tensor b) {
        if (a.d.length != b.d.length)
            throw new IllegalArgumentException("add size mismatch " + a.d.length + " vs " + b.d.length);
        Tensor y = new Tensor(a.N, a.C, a.H, a.W);
        for (int i = 0; i < a.d.length; i++) y.d[i] = a.d[i] + b.d[i];
        return y;
    }

    public static Tensor scale(Tensor a, float k) {
        Tensor y = a.copy();
        for (int i = 0; i < y.d.length; i++) y.d[i] *= k;
        return y;
    }

    public static Tensor stack(Tensor... ts) {
        int n = 0;
        for (Tensor t : ts) n += t.d.length;
        float[] out = new float[n];
        int off = 0;
        for (Tensor t : ts) { System.arraycopy(t.d, 0, out, off, t.d.length); off += t.d.length; }
        Tensor first = ts[0];
        int totalN = 0;
        for (Tensor t : ts) totalN += t.N;
        return new Tensor(totalN, first.C, first.H, first.W, out);
    }

    /** 从 N x C x 1 x 1 特征张量取第 i 个样本的向量。 */
    public static float[] row(Tensor f, int i) {
        int c = f.C;
        float[] v = new float[c];
        System.arraycopy(f.d, i * c, v, 0, c);
        return v;
    }
}
