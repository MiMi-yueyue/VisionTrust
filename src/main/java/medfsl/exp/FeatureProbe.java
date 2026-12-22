package medfsl.exp;

import medfsl.data.Dataset;
import medfsl.nn.ResNet12;
import medfsl.tensor.Tensor;

import java.nio.file.Paths;

/** 开发期探针：检查导出权重在评测路径上的特征是否正常。 */
public final class FeatureProbe {
    public static void main(String[] a) throws Exception {
        Setup s = Setup.load(Paths.get("data/bloodmnist.npz"));
        ResNet12 net = ModelIO.load(Paths.get(a.length > 0 ? a[0] : "models/proto.bin"));
        boolean trainMode = a.length > 1 && a[1].equals("train");
        net.setTrain(trainMode);
        medfsl.nn.BatchNorm bn0 = net.batchNorms().get(0);
        System.out.printf("stem BN: runMean[0..2]=%.4f %.4f %.4f  runVar[0..2]=%.4f %.4f %.4f%n",
                bn0.runMean[0], bn0.runMean[1], bn0.runMean[2], bn0.runVar[0], bn0.runVar[1], bn0.runVar[2]);
        Dataset ds = s.test;
        int[] ids = {0, 1, 2, 3, 4, 5, 6, 7};
        float[][] f = new float[ids.length][];
        for (int i = 0; i < ids.length; i++) {
            int stride = 3 * 28 * 28;
            Tensor x = new Tensor(1, 3, 28, 28);
            for (int c = 0; c < 3; c++)
                for (int j = 0; j < 784; j++)
                    x.d[c * 784 + j] = (ds.x[ids[i] * stride + c * 784 + j] - s.mean[c]) / s.std[c];
            Tensor ft = net.features(x);
            f[i] = new float[ft.d.length];
            System.arraycopy(ft.d, 0, f[i], 0, f[i].length);
        }
        for (int i = 0; i < ids.length; i++) {
            double n = 0;
            for (float v : f[i]) n += (double) v * v;
            System.out.printf("id=%d label=%d |f|=%.4f  f[0..5]=%.3f %.3f %.3f %.3f %.3f %.3f%n",
                    ids[i], ds.y[ids[i]], Math.sqrt(n), f[i][0], f[i][1], f[i][2], f[i][3], f[i][4], f[i][5]);
        }
        for (int i = 0; i < 4; i++)
            for (int j = i + 1; j < 4; j++)
                System.out.printf("cos(%d,%d)=%.3f  ", ids[i], ids[j], cos(f[i], f[j]));
        System.out.println();
        // 简单 5-shot 检查：用前 5 张同标签图像做原型
        double s1 = 0;
        for (int i = 0; i < f.length; i++)
            for (int j = 0; j < i; j++) s1 += Math.abs(cos(f[i], f[j]));
        System.out.printf("平均 |cos| = %.4f%n", s1 / (f.length * (f.length - 1) / 2));
    }

    static double cos(float[] a, float[] b) {
        double d = 0, x = 0, y = 0;
        for (int i = 0; i < a.length; i++) { d += (double) a[i] * b[i]; x += (double) a[i] * a[i]; y += (double) b[i] * b[i]; }
        return d / (Math.sqrt(x * y) + 1e-9);
    }
}
