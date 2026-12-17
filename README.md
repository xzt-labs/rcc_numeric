# RCC Numeric / RCC AI

RCC es un proyecto de framework de IA nativo en C++17. El objetivo es ejecutar y entrenar modelos sin que Python sea una dependencia de ejecución. La API actual es experimental y constituye una primera base, no un framework completo ni compatible todavía con modelos de producción.

## Requisitos

- Compilador C++17 (GCC, Clang o MSVC).
- CMake 3.16 o posterior.
- GCC o Clang para AddressSanitizer y UndefinedBehaviorSanitizer.

## Compilar y probar

Debug:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Release:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure
```

Sanitizadores:

```bash
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DRCC_ENABLE_SANITIZERS=ON
cmake --build build-sanitize --parallel
ctest --test-dir build-sanitize --output-on-failure
```

## API disponible

El encabezado agregado `#include "rcc/rcc.hpp"` reúne los módulos actuales.

- **Tensores:** almacenamiento compartido, vistas, strides, slicing positivo, transpose, reshape, squeeze/expand_dims y broadcasting.
- **Operaciones:** suma, resta, multiplicación, división, funciones elementales y promoción de tipos.
- **Álgebra lineal inicial:** producto matricial 2D, producto punto, suma y media global, reducción por eje.
- **Neural network inicial:** ReLU, sigmoid, tanh, softmax por filas y MSE.
- **Funciones de pérdida autodiferenciables:** MSE y entropía cruzada multiclase estable sobre logits.
- **Autograd inicial:** grafo de diferenciación inversa para operaciones elementales, ReLU, sigmoid, suma/media, producto matricial y capa lineal con bias.
- **Capas:** capa densa `nn::Linear` con inicialización reproducible.
- **Optimizadores:** SGD y Adam.
- **Entrenamiento:** función `training::train_step` para calcular pérdida, propagar gradientes y actualizar parámetros.

## Ejemplo mínimo

```cpp
#include "rcc/rcc.hpp"

int main() {
    rcc::nn::Linear layer(3, 2);
    rcc::autodiff::Variable input(
        rcc::Tensor<double>({1, 3}, {0.2, 0.4, 0.6}), false
    );
    auto output = layer.forward(input);
    return output.data().shape() == std::vector<std::size_t>({1, 2}) ? 0 : 1;
}
```

- **Datos:** `Dataset` con batching, barajado reproducible y descarte opcional del último lote.
- **Persistencia inicial:** serialización binaria versionada de tensores RCCN con límite configurable de elementos al cargar.

## Límites conocidos de esta etapa

- Autograd trabaja únicamente con `double`; las operaciones autodiferenciables elementales requieren formas iguales (sin broadcasting).
- Las operaciones de álgebra lineal son CPU y no están optimizadas con BLAS/SIMD.
- Softmax actual requiere matrices 2D y normaliza por fila.
- La capa Linear admite entradas 2D [batch, in], pesos [in, out] y bias [out].
- El entrenamiento actual es un paso básico; todavía no hay gestor de épocas, datasets, batching, métricas ni checkpoints.
- La serialización actual guarda tensores individuales; todavía no hay checkpoints completos de modelos, tokenizadores, ejecución de Transformers/LLM ni carga de formatos externos.
- El formato binario inicial usa representación nativa de tipos y endianess; no es todavía un formato portable entre arquitecturas.
- No hay strides negativos ni slicing inverso; reshape requiere contigüidad.
- No hay garantías de ABI/API estable.

## Dirección del proyecto

El desarrollo se organizará en módulos verificables: núcleo numérico, álgebra lineal, autograd, capas y pérdidas, optimizadores y entrenamiento, datasets, serialización, tokenización, runtime de inferencia y backends acelerados. Cada módulo deberá tener pruebas unitarias y de integración antes de considerarse aceptado.

La meta es eliminar Python como dependencia obligatoria de ejecución; no se promete compatibilidad universal con todos los modelos o formatos hasta implementar y validar cada backend.
