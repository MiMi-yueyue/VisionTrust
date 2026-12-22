package medfsl.nn;

import java.util.Arrays;

/** 可训练参数：值 + 梯度，供优化器与序列化使用。 */
public final class Param {
    public final String name;
    public final float[] v;
    public final float[] g;

    public Param(String name, int size) {
        this.name = name;
        this.v = new float[size];
        this.g = new float[size];
    }

    public Param(String name, float[] values) {
        this.name = name;
        this.v = values;
        this.g = new float[values.length];
    }

    public int size() { return v.length; }

    public void zeroGrad() { Arrays.fill(g, 0f); }
}
