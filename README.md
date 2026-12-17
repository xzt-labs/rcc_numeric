# RCC Numeric

RCC Numeric es una biblioteca pequeña de tensores numericos en C++17. La implementacion de `Tensor<T>` y las operaciones se encuentran en headers.

## Requisitos

- Compilador compatible con C++17 (GCC, Clang o MSVC).
- CMake 3.16 o posterior.

## Compilar y ejecutar pruebas

Desde la raiz del repositorio:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Para ejecutar las pruebas con AddressSanitizer y UndefinedBehaviorSanitizer
(usando GCC o Clang):

```bash
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DRCC_ENABLE_SANITIZERS=ON
cmake --build build-sanitize --parallel
ctest --test-dir build-sanitize --output-on-failure
```

Para compilar la biblioteca sin los ejecutables de prueba:

```bash
cmake -S . -B build -DRCC_BUILD_TESTS=OFF
cmake --build build --parallel
```

## Uso basico

```cpp
#include "rcc/operations.hpp"

#include <cstdint>

int main() {
    rcc::Tensor<float> a({2, 2}, {1, 2, 3, 4});
    rcc::Tensor<float> b({2}, {10, 20});

    auto c = rcc::add(a, b);       // broadcasting
    auto d = rcc::multiply(c, 2);  // operacion con escalar

    return d.at({1, 1}) == 48.0f ? 0 : 1;
}
```

## Tipos admitidos

- `float` (`float32`)
- `double` (`float64`)
- `std::int32_t` (`int32`)
- `std::int64_t` (`int64`)

Los tipos no incluidos en esta lista se rechazan en tiempo de compilacion.

## Funcionalidad implementada

- Almacenamiento compartido mediante vistas.
- Indexacion multidimensional y strides en bytes.
- Slicing de un eje con paso positivo.
- Transpose, reshape de vistas contiguas, expand_dims y squeeze.
- Broadcasting para operaciones binarias.
- Promocion de tipos para operaciones tensor-tensor y tensor-escalar.
- Deteccion de overflow en suma, resta y multiplicacion de resultados enteros.
- `fill()` sobre tensores contiguos y vistas con strides.

## Limites actuales

- No se implementan strides negativos ni slicing inverso.
- `reshape()` requiere una vista contigua.
- No hay operaciones de asignacion/arithmetic in-place.
- La division de enteros produce resultados `float64`; la division por cero sigue las reglas de coma flotante.
- No se ofrece todavia una API de reducciones, productos matriciales ni algebra lineal.
- Las pruebas existentes usan `assert`. CMake desactiva `NDEBUG` para los ejecutables de prueba, por lo que las comprobaciones permanecen activas tambien en configuraciones `Release`.

## Estado

La API es experimental. La compilacion y ejecucion de las pruebas deben verificarse en el entorno de desarrollo antes de considerar estable una version.
