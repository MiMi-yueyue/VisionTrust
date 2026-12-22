package medfsl.exp;

import medfsl.data.Dataset;

/**
 * 采集条件漂移模拟：模拟不同设备/染色批次带来的增益、伽马、偏置与噪声差异。
 * 用于构造「域漂移」评测协议，考察特征分布校准在真实场景下的作用。
 */
public final class Transforms {
    private Transforms() {}

    public static Dataset applyAcquisitionShift(Dataset ds, double gain, double gamma, double bias, double noise, long seed) {
        java.util.Random rnd = new java.util.Random(seed);
        int stride = ds.c * ds.h * ds.w;
        float[] nx = new float[ds.x.length];
        for (int i = 0; i < ds.n; i++) {
            double n1 = rnd.nextGaussian(), n2 = rnd.nextGaussian();
            for (int ch = 0; ch < ds.c; ch++) {
                double perCh = 1.0 + 0.02 * (ch == 0 ? n1 : (ch == 1 ? n2 : n1 - n2));
                for (int j = 0; j < ds.h * ds.w; j++) {
                    double v = ds.x[i * stride + ch * ds.h * ds.w + j];
                    v = Math.pow(Math.min(1, Math.max(0, v * gain * perCh)), gamma) + bias;
                    if (noise > 0) v += noise * rnd.nextGaussian();
                    nx[i * stride + ch * ds.h * ds.w + j] = (float) Math.min(1, Math.max(0, v));
                }
            }
        }
        return new Dataset(ds.n, ds.c, ds.h, ds.w, nx, ds.y.clone(), ds.classNames);
    }
}
