package medfsl.data;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Path;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * 极简 NPY/NPZ 读取器：解析 .npy 头部（descr/shape/fortran_order），
 * 把 uint8 图像张量解成 [0,1] 的 float。
 */
public final class NpyReader {
    private NpyReader() {}

    public static final class Array {
        public final int[] shape;
        public final char kind;      // 'u' uint8, 'f' float
        public final float[] data;   // 展平后的值
        public Array(int[] shape, char kind, float[] data) {
            this.shape = shape; this.kind = kind; this.data = data;
        }
        public int size() {
            int n = 1;
            for (int s : shape) n *= s;
            return n;
        }
    }

    public static Array readNpy(byte[] raw) throws IOException {
        if (raw.length < 128) throw new IOException("npy too small");
        if ((raw[0] & 0xFF) != 0x93 || raw[1] != 'N' || raw[2] != 'U') throw new IOException("not npy");
        int major = raw[6];
        int headerLen;
        int headerStart;
        if (major == 1) {
            headerLen = (raw[8] & 0xFF) | ((raw[9] & 0xFF) << 8);
            headerStart = 10;
        } else {
            headerLen = (raw[8] & 0xFF) | ((raw[9] & 0xFF) << 8) | ((raw[10] & 0xFF) << 16) | ((raw[11] & 0xFF) << 24);
            headerStart = 12;
        }
        String header = new String(raw, headerStart, headerLen, java.nio.charset.StandardCharsets.ISO_8859_1);
        String descr = between(header, "'descr':", ",");
        descr = descr.trim().replace("'", "").replace("\"", "");
        String shapeStr = between(header, "'shape':", ")");
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("\\d+").matcher(shapeStr);
        java.util.ArrayList<Integer> dims = new java.util.ArrayList<>();
        while (m.find()) dims.add(Integer.parseInt(m.group()));
        int[] shape = new int[dims.size()];
        for (int i = 0; i < shape.length; i++) shape[i] = dims.get(i);

        int dataStart = headerStart + headerLen;
        int total = 1;
        for (int s : shape) total *= s;
        float[] out = new float[total];

        if (descr.endsWith("u1") || descr.endsWith("b1")) {
            // 保留原始 0..255 整数，由调用方决定是否归一化（标签不能除以 255）
            for (int i = 0; i < total; i++) out[i] = raw[dataStart + i] & 0xFF;
            return new Array(shape, 'u', out);
        } else if (descr.endsWith("f4")) {
            java.nio.FloatBuffer fb = java.nio.ByteBuffer.wrap(raw, dataStart, total * 4)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            fb.get(out);
            return new Array(shape, 'f', out);
        } else if (descr.endsWith("i8") || descr.endsWith("u8")) {
            java.nio.LongBuffer lb = java.nio.ByteBuffer.wrap(raw, dataStart, total * 8)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN).asLongBuffer();
            for (int i = 0; i < total; i++) out[i] = lb.get(i);
            return new Array(shape, 'f', out);
        }
        throw new IOException("unsupported dtype " + descr);
    }

    private static String between(String s, String from, String to) {
        int i = s.indexOf(from);
        if (i < 0) throw new IllegalArgumentException("header missing " + from);
        int j = s.indexOf(to, i + from.length());
        if (j < 0) j = s.length();
        return s.substring(i + from.length(), j);
    }

    /** 从 npz（zip）中读取指定成员。 */
    public static Array readMember(Path npz, String member) throws IOException {
        try (ZipFile zf = new ZipFile(npz.toFile())) {
            ZipEntry e = zf.getEntry(member);
            if (e == null) throw new IOException("member not found: " + member + " in " + npz);
            try (InputStream in = zf.getInputStream(e)) {
                byte[] raw = in.readAllBytes();
                return readNpy(raw);
            }
        }
    }
}
