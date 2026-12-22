package medfsl.tensor;

import java.util.stream.IntStream;

/** 极简并行原语：把 [0,total) 切成线程块，用公共 ForkJoinPool 并行执行。 */
public final class Par {
    private Par() {}

    public static final int THREADS = Integer.getInteger("fsl.threads",
            Math.max(1, Runtime.getRuntime().availableProcessors() - 2));

    public interface RangeOp { void run(int from, int to); }

    public static void forRange(int total, RangeOp op) {
        if (total <= 0) return;
        int chunks = Math.min(THREADS, total);
        if (chunks <= 1 || total < 64) { op.run(0, total); return; }
        int chunk = (total + chunks - 1) / chunks;
        IntStream.range(0, chunks).parallel().forEach(ci -> {
            int from = ci * chunk, to = Math.min(total, from + chunk);
            if (from < to) op.run(from, to);
        });
    }
}
