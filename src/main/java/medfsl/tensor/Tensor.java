package medfsl.tensor;

/** 4D NCHW 张量。所有算子均为就地/新建 float[]，无第三方依赖。 */
public final class Tensor {
    public final int N, C, H, W;
    public final float[] d;

    public Tensor(int n, int c, int h, int w) {
        this.N = n; this.C = c; this.H = h; this.W = w;
        this.d = new float[n * c * h * w];
    }

    public Tensor(int n, int c, int h, int w, float[] data) {
        this.N = n; this.C = c; this.H = h; this.W = w;
        if (data.length != n * c * h * w) throw new IllegalArgumentException("size mismatch");
        this.d = data;
    }

    public int size() { return N * C * H * W; }
    public int hw() { return H * W; }
    public int chw() { return C * H * W; }

    public int idx(int n, int c, int h, int w) { return ((n * C + c) * H + h) * W + w; }

    public float get(int n, int c, int h, int w) { return d[idx(n, c, h, w)]; }

    public void set(int n, int c, int h, int w, float v) { d[idx(n, c, h, w)] = v; }

    public Tensor copy() { return new Tensor(N, C, H, W, d.clone()); }

    public void fill(float v) { java.util.Arrays.fill(d, v); }

    public double mean() {
        double s = 0; for (float v : d) s += v; return s / d.length;
    }

    public double std() {
        double m = mean(), s = 0;
        for (float v : d) { double t = v - m; s += t * t; }
        return Math.sqrt(s / d.length);
    }

    /** 逐通道均值（C 维），用于校准统计量。 */
    public float[] channelMean() {
        float[] m = new float[C];
        int hw = H * W;
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++) {
                int off = (n * C + c) * hw;
                double s = 0;
                for (int i = 0; i < hw; i++) s += d[off + i];
                m[c] += (float) (s / hw);
            }
        for (int c = 0; c < C; c++) m[c] /= N;
        return m;
    }

    /** 逐通道方差（总体方差，C 维）。 */
    public float[] channelVar() {
        float[] m = channelMean();
        float[] v = new float[C];
        int hw = H * W;
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++) {
                int off = (n * C + c) * hw;
                double s = 0;
                for (int i = 0; i < hw; i++) { double t = d[off + i] - m[c]; s += t * t; }
                v[c] += (float) (s / hw);
            }
        for (int c = 0; c < C; c++) v[c] = Math.max(v[c] / N, 1e-8f);
        return v;
    }

    @Override public String toString() {
        return String.format("Tensor[%d,%d,%d,%d]", N, C, H, W);
    }
}
