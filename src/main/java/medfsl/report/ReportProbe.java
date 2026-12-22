package medfsl.report;

import java.nio.file.Paths;

/** 开发期：用指定目录跑一次报告生成，便于在不影响主实验的情况下验证模板。 */
public final class ReportProbe {
    public static void main(String[] a) throws Exception {
        new ReportGenerator(Paths.get(a[0]), Paths.get(a[1]), Paths.get(a[2])).build();
    }
}
