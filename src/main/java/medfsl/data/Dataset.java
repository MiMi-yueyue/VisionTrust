package medfsl.data;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** 内存图像集（NCHW float，[0,1] 区间），附带标签与类别名。 */
public final class Dataset {
    public final int n, c, h, w;
    public final float[] x;      // n*c*h*w
    public final int[] y;        // n
    public final int classes;
    public final String[] classNames;

    public Dataset(int n, int c, int h, int w, float[] x, int[] y, String[] classNames) {
        this.n = n; this.c = c; this.h = h; this.w = w;
        this.x = x; this.y = y;
        this.classes = classNames.length;
        this.classNames = classNames;
    }

    /** 单张图（CHW）拷贝。 */
    public float[] image(int i) {
        float[] out = new float[c * h * w];
        System.arraycopy(x, i * c * h * w, out, 0, out.length);
        return out;
    }

    /** 按标签分组的下标表。 */
    public List<int[]> indexByClass() {
        List<List<Integer>> tmp = new ArrayList<>();
        for (int i = 0; i < classes; i++) tmp.add(new ArrayList<>());
        for (int i = 0; i < n; i++) tmp.get(y[i]).add(i);
        List<int[]> out = new ArrayList<>();
        for (List<Integer> l : tmp) {
            int[] a = new int[l.size()];
            for (int i = 0; i < a.length; i++) a[i] = l.get(i);
            out.add(a);
        }
        return out;
    }

    /** 子集（保留下标映射的原顺序）。 */
    public Dataset subset(int[] idx) {
        int m = idx.length;
        float[] nx = new float[m * c * h * w];
        int[] ny = new int[m];
        int stride = c * h * w;
        for (int i = 0; i < m; i++) {
            System.arraycopy(x, idx[i] * stride, nx, i * stride, stride);
            ny[i] = y[idx[i]];
        }
        return new Dataset(m, c, h, w, nx, ny, classNames);
    }

    /** 仅保留给定类别的样本，并把标签重映射为 0..k-1。 */
    public Dataset filterClasses(int[] keepClasses) {
        int k = keepClasses.length;
        int[] remap = new int[classes];
        java.util.Arrays.fill(remap, -1);
        for (int i = 0; i < k; i++) remap[keepClasses[i]] = i;
        List<Integer> keep = new ArrayList<>();
        for (int i = 0; i < n; i++) if (remap[y[i]] >= 0) keep.add(i);
        int m = keep.size();
        int stride = c * h * w;
        float[] nx = new float[m * stride];
        int[] ny = new int[m];
        for (int i = 0; i < m; i++) {
            int src = keep.get(i);
            System.arraycopy(x, src * stride, nx, i * stride, stride);
            ny[i] = remap[y[src]];
        }
        String[] names = new String[k];
        for (int i = 0; i < k; i++) names[i] = classNames[keepClasses[i]];
        return new Dataset(m, c, h, w, nx, ny, names);
    }

    /** 每通道均值/方差（训练集统计，用于归一化）。 */
    public float[][] channelStats() {
        float[] mean = new float[c], var = new float[c];
        int hw = h * w;
        for (int ch = 0; ch < c; ch++) {
            double s = 0, s2 = 0;
            for (int i = 0; i < n; i++) {
                int off = i * c * hw + ch * hw;
                for (int j = 0; j < hw; j++) { double v = x[off + j]; s += v; s2 += v * v; }
            }
            double cnt = (double) n * hw;
            mean[ch] = (float) (s / cnt);
            var[ch] = (float) Math.max(1e-6, s2 / cnt - (s / cnt) * (s / cnt));
        }
        return new float[][]{mean, var};
    }

    public static Dataset loadNpz(Path npz, String split, String[] classNames) throws java.io.IOException {
        NpyReader.Array imgs = NpyReader.readMember(npz, split + "_images.npy");
        NpyReader.Array labs = NpyReader.readMember(npz, split + "_labels.npy");
        int[] sh = imgs.shape;
        int n, c, h, w;
        if (sh.length == 4) { n = sh[0]; h = sh[1]; w = sh[2]; c = sh[3]; }
        else throw new IllegalArgumentException("unexpected image shape " + java.util.Arrays.toString(sh));
        int[] y = new int[n];
        for (int i = 0; i < n; i++) y[i] = (int) labs.data[i];
        // NHWC -> NCHW
        float[] x = new float[n * c * h * w];
        int hw = h * w;
        for (int i = 0; i < n; i++)
            for (int ch = 0; ch < c; ch++)
                for (int j = 0; j < hw; j++)
                    x[i * c * hw + ch * hw + j] = imgs.data[(i * hw + j) * c + ch] / 255f;
        return new Dataset(n, c, h, w, x, y, classNames);
    }
}
