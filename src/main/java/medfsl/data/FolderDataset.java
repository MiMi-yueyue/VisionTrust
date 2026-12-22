package medfsl.data;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * 目录式数据集加载：根目录下每个子目录是一个类别，里面是图像文件。
 * 用于接入 mini-ImageNet / tiered-ImageNet / 自建医疗数据集（无需改代码）。
 */
public final class FolderDataset {
    private FolderDataset() {}

    static final Set<String> EXT = Set.of("png", "jpg", "jpeg", "bmp", "webp");

    /** 读取 dir 下所有类别子目录，图像统一缩放到 size×size。 */
    public static Dataset load(Path dir, int size) throws IOException {
        if (!Files.isDirectory(dir)) throw new IOException("不是目录: " + dir);
        List<Path> classDirs = new ArrayList<>();
        try (var s = Files.list(dir)) {
            s.filter(Files::isDirectory).sorted().forEach(classDirs::add);
        }
        if (classDirs.size() < 2) throw new IOException("目录下至少需要 2 个类别子目录: " + dir);

        List<float[]> images = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        List<String> names = new ArrayList<>();
        for (int c = 0; c < classDirs.size(); c++) {
            Path cd = classDirs.get(c);
            names.add(cd.getFileName().toString());
            List<Path> files = new ArrayList<>();
            try (var s = Files.list(cd)) {
                s.filter(Files::isRegularFile).filter(p -> {
                    String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                    int dot = n.lastIndexOf('.');
                    return dot > 0 && EXT.contains(n.substring(dot + 1));
                }).sorted().forEach(files::add);
            }
            for (Path f : files) {
                float[] img = readImage(f, size);
                if (img != null) { images.add(img); labels.add(c); }
            }
        }
        if (images.isEmpty()) throw new IOException("没有读到任何图像: " + dir);
        Dataset d = toDataset(images, labels, names.toArray(new String[0]), size);
        return d;
    }

    /** 按给定类别顺序读取（缺失类别跳过），保证各 split 的标签语义一致。 */
    public static Dataset loadOrdered(Path dir, List<String> classes, int size) throws IOException {
        List<float[]> images = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        for (int c = 0; c < classes.size(); c++) {
            Path cd = dir.resolve(classes.get(c));
            if (!Files.isDirectory(cd)) continue;
            List<Path> files = new ArrayList<>();
            try (var s = Files.list(cd)) {
                s.filter(Files::isRegularFile).filter(p -> {
                    String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                    int dot = n.lastIndexOf('.');
                    return dot > 0 && EXT.contains(n.substring(dot + 1));
                }).sorted().forEach(files::add);
            }
            for (Path f : files) {
                float[] img = readImage(f, size);
                if (img != null) { images.add(img); labels.add(c); }
            }
        }
        if (images.isEmpty()) throw new IOException("没有读到任何图像: " + dir);
        return toDataset(images, labels, classes.toArray(new String[0]), size);
    }

    public static float[] readImage(Path f, int size) {        try {
            BufferedImage src = ImageIO.read(f.toFile());
            if (src == null) return null;
            BufferedImage bi = src;
            if (src.getWidth() != size || src.getHeight() != size) {
                bi = new BufferedImage(size, size, BufferedImage.TYPE_INT_RGB);
                Graphics2D g = bi.createGraphics();
                g.setRenderingHint(java.awt.RenderingHints.KEY_INTERPOLATION,
                        java.awt.RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                g.drawImage(src, 0, 0, size, size, null);
                g.dispose();
            }
            float[] out = new float[3 * size * size];
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++) {
                    int rgb = bi.getRGB(x, y);
                    out[y * size + x] = ((rgb >> 16) & 0xFF) / 255f;
                    out[size * size + y * size + x] = ((rgb >> 8) & 0xFF) / 255f;
                    out[2 * size * size + y * size + x] = (rgb & 0xFF) / 255f;
                }
            return out;
        } catch (Exception e) {
            return null;
        }
    }

    static Dataset toDataset(List<float[]> images, List<Integer> labels, String[] names, int size) {
        int n = images.size();
        float[] x = new float[n * 3 * size * size];
        int[] y = new int[n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(images.get(i), 0, x, i * 3 * size * size, 3 * size * size);
            y[i] = labels.get(i);
        }
        return new Dataset(n, 3, size, size, x, y, names);
    }

    /** 把若干目录合并成一个数据集（标签重映射到全局类别）。 */
    public static Dataset merge(List<Path> dirs, int size) throws IOException {
        Map<String, Integer> classIdx = new TreeMap<>();
        List<Path> pending = new ArrayList<>();
        for (Path d : dirs) {
            if (!Files.isDirectory(d)) continue;
            try (var s = Files.list(d)) {
                s.filter(Files::isDirectory).sorted().forEach(cd -> classIdx.putIfAbsent(cd.getFileName().toString(), classIdx.size()));
            }
            pending.add(d);
        }
        List<float[]> images = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        for (Path d : pending) {
            try (var s = Files.list(d)) {
                List<Path> cds = new ArrayList<>();
                s.filter(Files::isDirectory).sorted().forEach(cds::add);
                for (Path cd : cds) {
                    int lab = classIdx.get(cd.getFileName().toString());
                    List<Path> files = new ArrayList<>();
                    try (var fs = Files.list(cd)) {
                        fs.filter(Files::isRegularFile).sorted().forEach(files::add);
                    }
                    for (Path f : files) {
                        float[] img = readImage(f, size);
                        if (img != null) { images.add(img); labels.add(lab); }
                    }
                }
            }
        }
        String[] names = new String[classIdx.size()];
        for (Map.Entry<String, Integer> e : classIdx.entrySet()) names[e.getValue()] = e.getKey();
        return toDataset(images, labels, names, size);
    }
}
