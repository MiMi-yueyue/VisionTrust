package medfsl.algo;

import medfsl.data.Dataset;
import medfsl.nn.ResNet12;
import medfsl.tensor.Tensor;

/** 把图像批量送进骨干网络，得到 GAP 特征（N x D）。 */
public final class FeatureBank {
    private FeatureBank() {}

    public static Tensor batch(Dataset ds, int[] idx, float[] mean, float[] std) {
        return batch(ds, idx, mean, std, null);
    }

    /**
     * 取一批图像为张量。rnd 非空时做轻量增广（水平翻转 + 亮度/对比度 + 高斯噪声），
     * 仅用于训练，评测时必须传 null。
     */
    public static Tensor batch(Dataset ds, int[] idx, float[] mean, float[] std, java.util.Random rnd) {
        int c = ds.c, h = ds.h, w = ds.w;
        int hw = h * w;
        Tensor x = new Tensor(idx.length, c, h, w);
        for (int i = 0; i < idx.length; i++) {
            int src = idx[i] * c * hw;
            boolean flip = rnd != null && rnd.nextBoolean();
            double contrast = rnd == null ? 1 : 0.85 + 0.3 * rnd.nextDouble();
            double bright = rnd == null ? 0 : (rnd.nextDouble() - 0.5) * 0.16;
            double noise = rnd == null ? 0 : 0.02;
            for (int ch = 0; ch < c; ch++) {
                int off = i * c * hw + ch * hw;
                for (int yy = 0; yy < h; yy++)
                    for (int xx = 0; xx < w; xx++) {
                        int sx = flip ? (w - 1 - xx) : xx;
                        float v = ds.x[src + ch * hw + yy * w + sx];
                        if (rnd != null) {
                            v = (float) ((v - 0.5) * contrast + 0.5 + bright);
                            if (noise > 0) v += (float) (noise * rnd.nextGaussian());
                            v = Math.min(1f, Math.max(0f, v));
                        }
                        x.d[off + yy * w + xx] = (v - mean[ch]) / std[ch];
                    }
            }
        }
        return x;
    }

    public static float[][] embed(ResNet12 net, Dataset ds, int[] idx, float[] mean, float[] std, int chunk) {
        int d = net.featureDim();
        float[][] out = new float[idx.length][d];
        for (int s = 0; s < idx.length; s += chunk) {
            int e = Math.min(idx.length, s + chunk);
            int[] sub = new int[e - s];
            System.arraycopy(idx, s, sub, 0, e - s);
            Tensor x = batch(ds, sub, mean, std);
            Tensor f = net.features(x);
            for (int i = 0; i < e - s; i++)
                System.arraycopy(f.d, i * d, out[s + i], 0, d);
        }
        return out;
    }

    public static float[][] embedAll(ResNet12 net, Dataset ds, float[] mean, float[] std) {
        int[] all = new int[ds.n];
        for (int i = 0; i < ds.n; i++) all[i] = i;
        return embed(net, ds, all, mean, std, 50);
    }
}
