package medfsl.algo;

/**
 * 特征均值-方差校准（MVC）。
 *
 * 记基类（训练类别）特征的第 j 维均值 μ_bj、标准差 σ_bj；
 * 当前 episode 支撑集特征的均值 μ_tj、全局尺度 σ_t。
 * 校准把任务特征拉回基类分布：
 *
 *   z' = (z - μ_mix) * (σ_b / σ_mix) + μ_b
 *   μ_mix = (1-β)·μ_t + β·μ_b
 *   σ_mix = sqrt((1-α)·σ_t² + α·σ_b²)
 *
 * α→1、β→1 时退化为恒等变换（不校准）；α=β=0 时完全使用任务统计。
 * α/β 控制对小样本统计量的收缩（shrinkage），避免 K-shot 噪声被放大。
 */
public final class Calibrator {
    public final int d;
    public final float[] baseMean;
    public final float[] baseVar;
    public final float[] baseStd;
    public final float scaleBase;   // sqrt(mean_d baseVar)
    public final boolean perDimScale;

    public Calibrator(float[][] baseFeat, boolean perDimScale) {
        this.d = baseFeat[0].length;
        this.perDimScale = perDimScale;
        int n = baseFeat.length;
        baseMean = new float[d];
        baseVar = new float[d];
        baseStd = new float[d];
        for (float[] z : baseFeat)
            for (int j = 0; j < d; j++) baseMean[j] += z[j];
        for (int j = 0; j < d; j++) baseMean[j] /= n;
        for (float[] z : baseFeat)
            for (int j = 0; j < d; j++) { float t = z[j] - baseMean[j]; baseVar[j] += t * t; }
        double m = 0;
        for (int j = 0; j < d; j++) {
            baseVar[j] = Math.max(1e-8f, baseVar[j] / (n - 1));
            baseStd[j] = (float) Math.sqrt(baseVar[j]);
            m += baseVar[j];
        }
        this.scaleBase = (float) Math.sqrt(m / d);
    }

    public float[] taskMean(float[][] sup) {
        float[] mu = new float[d];
        for (float[] z : sup) for (int j = 0; j < d; j++) mu[j] += z[j];
        for (int j = 0; j < d; j++) mu[j] /= sup.length;
        return mu;
    }

    /** 任务全局尺度：各维标准差的均方根（对少量样本更稳健）。 */
    public float taskScale(float[][] sup) {
        float[] mu = taskMean(sup);
        double s = 0;
        for (float[] z : sup) for (int j = 0; j < d; j++) { double t = z[j] - mu[j]; s += t * t; }
        s /= (double) sup.length * d;
        return (float) Math.sqrt(Math.max(s, 1e-8));
    }

    public float[] apply(float[] z, float[] taskMean, float taskScale, double alpha, double beta) {
        float[] out = new float[d];
        float sigmaMix = (float) Math.sqrt((1 - alpha) * (double) taskScale * taskScale + alpha * (double) scaleBase * scaleBase);
        float ratio = scaleBase / Math.max(sigmaMix, 1e-8f);
        for (int j = 0; j < d; j++) {
            float muMix = (float) ((1 - beta) * taskMean[j] + beta * baseMean[j]);
            out[j] = (z[j] - muMix) * ratio + baseMean[j];
        }
        return out;
    }

    /** 逐维尺度版本（消融用）。 */
    public float[] applyPerDim(float[] z, float[] taskMean, float[] taskStd, double alpha, double beta) {
        float[] out = new float[d];
        for (int j = 0; j < d; j++) {
            float sMix = (float) Math.sqrt((1 - alpha) * (double) taskStd[j] * taskStd[j] + alpha * (double) baseVar[j]);
            float muMix = (float) ((1 - beta) * taskMean[j] + beta * baseMean[j]);
            out[j] = (z[j] - muMix) * (baseStd[j] / Math.max(sMix, 1e-8f)) + baseMean[j];
        }
        return out;
    }

    public float[] taskStd(float[][] sup) {
        float[] mu = taskMean(sup);
        float[] sd = new float[d];
        for (float[] z : sup) for (int j = 0; j < d; j++) { float t = z[j] - mu[j]; sd[j] += t * t; }
        for (int j = 0; j < d; j++) sd[j] = (float) Math.sqrt(Math.max(sd[j] / (sup.length - 1), 1e-8));
        return sd;
    }
}
