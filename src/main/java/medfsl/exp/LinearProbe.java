package medfsl.exp;

import medfsl.algo.ProtoNet;

/**
 * 线性探针（few-shot 文献里的 Baseline 分类头）：
 * 在支撑集特征上训练多项逻辑回归，再对查询集分类。
 */
public final class LinearProbe {
    private LinearProbe() {}

    public static float accuracy(float[][] sup, int[] supLab, float[][] qry, int[] qryLab,
                                 int nWay, int steps, double lr, double wd) {
        int d = sup[0].length, n = sup.length;
        float[][] w = new float[nWay][d];
        float[] b = new float[nWay];
        float[][] mw = new float[nWay][d], vw = new float[nWay][d];
        float[] mb = new float[nWay], vb = new float[nWay];
        for (int t = 1; t <= steps; t++) {
            float[][] a = new float[n][nWay];
            for (int i = 0; i < n; i++)
                for (int k = 0; k < nWay; k++) {
                    float s = b[k];
                    for (int j = 0; j < d; j++) s += w[k][j] * sup[i][j];
                    a[i][k] = s;
                }
            float[][] p = ProtoNet.softmax(a);
            float[][] gw = new float[nWay][d];
            float[] gb = new float[nWay];
            for (int i = 0; i < n; i++)
                for (int k = 0; k < nWay; k++) {
                    float g = (p[i][k] - (supLab[i] == k ? 1f : 0f)) / n;
                    gb[k] += g;
                    for (int j = 0; j < d; j++) gw[k][j] += g * sup[i][j];
                }
            double b1 = 0.9, b2 = 0.999, eps = 1e-8;
            for (int k = 0; k < nWay; k++) {
                for (int j = 0; j < d; j++) {
                    double g = gw[k][j] + wd * w[k][j];
                    mw[k][j] = (float) (b1 * mw[k][j] + (1 - b1) * g);
                    vw[k][j] = (float) (b2 * vw[k][j] + (1 - b2) * g * g);
                    double mh = mw[k][j] / (1 - Math.pow(b1, t));
                    double vh = vw[k][j] / (1 - Math.pow(b2, t));
                    w[k][j] -= (float) (lr * mh / (Math.sqrt(vh) + eps));
                }
                mb[k] = (float) (b1 * mb[k] + (1 - b1) * gb[k]);
                vb[k] = (float) (b2 * vb[k] + (1 - b2) * gb[k] * gb[k]);
                double mh = mb[k] / (1 - Math.pow(b1, t));
                double vh = vb[k] / (1 - Math.pow(b2, t));
                b[k] -= (float) (lr * mh / (Math.sqrt(vh) + eps));
            }
        }
        int hit = 0;
        for (int i = 0; i < qry.length; i++) {
            int best = 0;
            float bestS = -Float.MAX_VALUE;
            for (int k = 0; k < nWay; k++) {
                float s = b[k];
                for (int j = 0; j < d; j++) s += w[k][j] * qry[i][j];
                if (s > bestS) { bestS = s; best = k; }
            }
            if (best == qryLab[i]) hit++;
        }
        return (float) hit / qry.length;
    }
}
