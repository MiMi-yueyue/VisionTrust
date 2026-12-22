package medfsl.exp;

import medfsl.nn.Param;
import medfsl.nn.ResNet12;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;

/** 模型权重存取（自定义二进制格式，便于端侧直接解析）。格式含 BN 滑动统计量。 */
public final class ModelIO {
    private static final int MAGIC = 0x46534C32; // "FSL2"

    public static void save(ResNet12 net, Path p, float[] inMean, float[] inStd, String tag) throws IOException {
        Files.createDirectories(p.getParent());
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(p)))) {
            out.writeInt(MAGIC);
            out.writeUTF(tag == null ? "" : tag);
            out.writeInt(net.inH);
            out.writeInt(net.inW);
            out.writeInt(net.widths.length);
            for (int w : net.widths) out.writeInt(w);
            for (int b : net.blocksPerStage) out.writeInt(b);
            out.writeInt(net.inMean.length);
            for (int i = 0; i < net.inMean.length; i++) { out.writeFloat(net.inMean[i]); out.writeFloat(net.inStd[i]); }
            java.util.List<Param> ps = net.params();
            out.writeInt(ps.size());
            for (Param q : ps) {
                out.writeUTF(q.name);
                out.writeInt(q.size());
                for (float v : q.v) out.writeFloat(v);
            }
            java.util.List<medfsl.nn.BatchNorm> bns = net.batchNorms();
            out.writeInt(bns.size());
            for (medfsl.nn.BatchNorm bn : bns) {
                out.writeInt(bn.C);
                for (float v : bn.runMean) out.writeFloat(v);
                for (float v : bn.runVar) out.writeFloat(v);
            }
        }
    }

    public static ResNet12 load(Path p) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(p)))) {
            int magic = in.readInt();
            if (magic != MAGIC) throw new IOException("bad magic（旧版模型文件，请重新训练）");
            in.readUTF(); // tag
            int h = in.readInt(), w = in.readInt();
            int nStages = in.readInt();
            int[] widths = new int[nStages];
            for (int i = 0; i < nStages; i++) widths[i] = in.readInt();
            int[] blocks = new int[nStages];
            for (int i = 0; i < nStages; i++) blocks[i] = in.readInt();
            int nc = in.readInt();
            float[] mean = new float[nc], std = new float[nc];
            for (int i = 0; i < nc; i++) { mean[i] = in.readFloat(); std[i] = in.readFloat(); }
            ResNet12 net = new ResNet12(3, h, w, widths, blocks, 8, 1L);
            net.inMean = mean; net.inStd = std;
            int nParams = in.readInt();
            java.util.List<Param> ps = net.params();
            if (ps.size() != nParams) throw new IOException("param count mismatch " + ps.size() + " vs " + nParams);
            for (Param q : ps) {
                String name = in.readUTF();
                int len = in.readInt();
                if (len != q.size()) throw new IOException("param size mismatch on " + name);
                for (int i = 0; i < len; i++) q.v[i] = in.readFloat();
            }
            int nBn = in.readInt();
            java.util.List<medfsl.nn.BatchNorm> bns = net.batchNorms();
            if (nBn != bns.size()) throw new IOException("bn count mismatch " + bns.size() + " vs " + nBn);
            for (medfsl.nn.BatchNorm bn : bns) {
                int c = in.readInt();
                if (c != bn.C) throw new IOException("bn channel mismatch");
                for (int i = 0; i < c; i++) bn.runMean[i] = in.readFloat();
                for (int i = 0; i < c; i++) bn.runVar[i] = in.readFloat();
            }
            return net;
        }
    }
}
