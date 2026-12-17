# Informe de implementación: swapaxes y moveaxis

## Alcance

- Añadir `Tensor::swapaxes(axis1, axis2)`.
- Añadir `Tensor::moveaxis(source, destination)` para un eje y para listas de ejes.
- Reutilizar `transpose()`; las operaciones deben devolver vistas que comparten almacenamiento.
- No modificar operaciones numéricas ni otros componentes.

## Rama y trazabilidad

- Rama: `codex/swapaxes-moveaxis`
- Base: `main`
- No se ha fusionado ni modificado `main`.
- Commits de implementación y pruebas registrados en esta rama.

## Contrato implementado

- Acepta ejes negativos.
- Rechaza ejes fuera de rango con `std::out_of_range`.
- `moveaxis` exige igual cantidad de ejes source/destination.
- Rechaza ejes source duplicados y destinos duplicados con `std::invalid_argument`.
- El movimiento de varios ejes se aplica simultáneamente, ordenando las posiciones de destino.
- Una lista vacía representa una permutación identidad.
- Mantiene la semántica de vistas para tensores contiguos, no contiguos y vacíos.
- No copia los datos del tensor.

## Cobertura añadida

`tests/test_axis_manipulation.cpp` cubre:
- permutación, forma y strides de `swapaxes`;
- eje simple y movimiento simultáneo de múltiples ejes;
- índices negativos y eje identidad;
- memoria compartida;
- vistas no contiguas;
- tensores vacíos y escalares;
- listas vacías, duplicados, longitudes incompatibles y ejes fuera de rango.

## Validación reproducible

Desde la raíz del repositorio:

```bash
sh tests/run_all.sh
```

El script compila y ejecuta las seis suites con C++17, `-Wall -Wextra -Wpedantic`. Los binarios se crean en un directorio temporal y se eliminan al terminar.

## Estado de validación

- Inspección de arquitectura y reutilización de `transpose`: realizada.
- Revisión lógica independiente de la construcción del orden de ejes: realizada.
- Contraste independiente del algoritmo de orden con `numpy.moveaxis`: 46.677 combinaciones de rango/ejes comparadas; coincidencia en todas.
- Revisión remota del diff: realizada; los cambios están limitados a `tensor.hpp`, la nueva prueba de ejes, el ejecutor de pruebas, el workflow de validación y este informe.
- Workflow de GitHub Actions añadido para compilar/ejecutar las seis suites y ejecutar la prueba nueva con ASan/UBSan; su ejecución remota no se ha confirmado.
- Compilación real: APROBADA por ejecución local del usuario con GCC y C++17.
- Ejecución de las seis suites: APROBADA; las seis compilaron y finalizaron correctamente, incluida `test_axis_manipulation`.
- Pruebas con AddressSanitizer y UndefinedBehaviorSanitizer: APROBADAS; el ejecutable de manipulación de ejes terminó sin diagnósticos.
- Evidencia: salida de terminal proporcionada por el usuario en la sesión de validación; entorno reportado previamente: Ubuntu 24.04, GCC 13.3.0.
- Estado de entrega: LISTA PARA REVISIÓN E INTEGRACIÓN. No se ha fusionado con `main`.

Las aprobaciones anteriores corresponden a la ejecución local reportada por el usuario; no se atribuyen a una ejecución remota de CI.
