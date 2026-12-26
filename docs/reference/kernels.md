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
        - pauli_feature_map_kernel
        - z_feature_map_kernel
        - zz_feature_map_kernel
        - hardware_efficient_kernel
        - covariant_kernel
        - projected_quantum_features
        - default_projected_gamma

::: qcml.kernels.feature_maps

## Classical kernels

Each kernel takes `backend="numpy"`, `"jax"` or `"torch"`.

::: qcml.kernels.classical.linear_kernel
::: qcml.kernels.classical.polynomial_kernel
::: qcml.kernels.classical.sigmoid_kernel
::: qcml.kernels.classical.rbf_kernel
::: qcml.kernels.classical.gaussian_kernel
::: qcml.kernels.classical.laplacian_kernel
::: qcml.kernels.classical.cosine_kernel
::: qcml.kernels.classical.matern_kernel
::: qcml.kernels.classical.rational_quadratic_kernel
::: qcml.kernels.classical.periodic_kernel
::: qcml.kernels.classical.anova_kernel
::: qcml.kernels.classical.chi_squared_kernel
::: qcml.kernels.classical.histogram_intersection_kernel
::: qcml.kernels.classical.inverse_multiquadric_kernel
::: qcml.kernels.classical.cauchy_kernel
::: qcml.kernels.classical.exponential_chi2_kernel
::: qcml.kernels.classical.arc_cosine_kernel
::: qcml.kernels.classical.spectral_mixture_kernel

## Combining kernels and choosing gamma

::: qcml.kernels.combine.sum_kernel
::: qcml.kernels.combine.product_kernel
::: qcml.kernels.combine.CombinedKernel
::: qcml.kernels.bandwidth.median_gamma

## Qiskit circuits

::: qcml.kernels.qiskit_kernels

## Classical shadows

::: qcml.kernels.custom.shadow_kernel
::: qcml.kernels.analysis.classical_shadows
::: qcml.kernels.analysis.shadow_gram

## Shots and noise

::: qcml.kernels.analysis.sample_kernel
::: qcml.kernels.analysis.depolarize_kernel

## Concentration check

::: qcml.kernels.analysis.kernel_concentration

## Learned weights and matrix repair

::: qcml.kernels.multiple.learn_kernel_weights
::: qcml.kernels.analysis.check_gram
::: qcml.kernels.analysis.nearest_psd
::: qcml.kernels.analysis.center_gram

## Models that use these kernels

::: qcml.models.classical.kernel_models

## Approximations for large data

::: qcml.kernels.approximation.NystromFeatures
::: qcml.kernels.approximation.RandomFourierFeatures

## Your own quantum kernel

::: qcml.kernels.custom
    options:
      members:
        - fidelity_kernel
        - noisy_fidelity_kernel
        - projected_kernel
        - pauli_observables
        - train_kernel_alignment

## Kernel analysis

::: qcml.kernels.analysis
    options:
      members:
        - kernel_target_alignment
        - model_complexity
        - geometric_difference
        - effective_dimension
        - normalize_trace

## realsv backend

::: qcml.kernels.realsv_backend
    options:
      members:
        - realsv_fidelity_kernel
        - realsv_projected_kernel

## Data encodings

::: qcml.encoding
