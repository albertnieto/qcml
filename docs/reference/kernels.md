# qcml.kernels

## Quantum kernels

::: qcml.kernels.quantum_kernels
    options:
      members:
        - iqp_embedding_kernel
        - projected_quantum_kernel
        - separable_kernel
        - angle_embedding_kernel
        - amplitude_embedding_kernel
        - projected_quantum_features
        - default_projected_gamma

## Classical kernels

Each kernel takes `backend="numpy"`, `"jax"` or `"torch"`.

::: qcml.kernels.classical.linear_kernel
::: qcml.kernels.classical.polynomial_kernel
::: qcml.kernels.classical.sigmoid_kernel
::: qcml.kernels.classical.rbf_kernel
::: qcml.kernels.classical.gaussian_kernel
::: qcml.kernels.classical.laplacian_kernel
::: qcml.kernels.classical.cosine_kernel
::: qcml.kernels.classical.anova_kernel
::: qcml.kernels.classical.chi_squared_kernel
::: qcml.kernels.classical.histogram_intersection_kernel

## Kernel analysis

::: qcml.kernels.analysis
    options:
      members:
        - kernel_target_alignment
        - model_complexity
        - geometric_difference
        - effective_dimension
        - normalize_trace
