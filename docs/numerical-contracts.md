# Contratos numericos de RCC

Este documento define el comportamiento que las operaciones numericas publicas deben mantener. Los resultados se expresan en el dtype de salida y siguen IEEE 754 cuando no se indica otra politica.

## Operaciones elementales

- Division flotante por cero produce los valores IEEE 754 correspondientes (infinito con signo o NaN para 0/0); no se lanza una excepcion por defecto.
- Raiz cuadrada de un valor negativo produce NaN.
- Logaritmo de cero produce -infinito; logaritmo de un valor negativo produce NaN.
- NaN se propaga a traves de las operaciones aritmeticas ordinarias.
- Las operaciones enteras admitidas son int32 e int64. Suma, resta y multiplicación elementwise y escalar detectan overflow antes de ejecutar la operación y lanzan `std::overflow_error`; no hay wraparound ni saturación silenciosa.
- Las reducciones sum sobre int32 e int64 producen int64 y comprueban cada acumulación; el desbordamiento lanza std::overflow_error.
- mean, variance y stddev sobre enteros producen float64; estas estadísticas pueden perder precisión para valores int64 grandes.
- Tensor::astype<U>() ofrece conversiones explícitas entre los cuatro dtypes RCC. float-to-integer trunca hacia cero y rechaza NaN, infinitos y valores fuera de rango; integer-to-integer rechaza valores fuera de rango. integer-to-float permite pérdida de precisión; float-to-float rechaza overflow finito, pero conserva NaN e infinitos.
- Los dtypes de Tensor están restringidos a float32, float64, int32 e int64. bool y unsigned no forman parte del contrato actual.

## Softmax y LogSoftmax

Para cada slice de reduccion:

- Si contiene NaN, todos los resultados del slice son NaN.
- Si contiene uno o mas +infinito y no contiene NaN, la probabilidad se reparte uniformemente entre las posiciones +infinito; las demas reciben cero.
- Si todos los valores son -infinito, el resultado es NaN porque la normalizacion no esta definida.
- Para logits finitos se resta el maximo antes de exponentiar.
- LogSoftmax asigna -log(numero_de_maximos_infinitos) a cada +infinito y -infinito al resto cuando existen maximos +infinito.
- Para slices con +infinito, el backward de Softmax y LogSoftmax usa subgradiente cero, ya que la derivada ordinaria en logits infinitos no esta definida.

## LayerNorm y RMSNorm

- El ultimo eje es el eje de caracteristicas.
- Epsilon debe ser positivo y finito.
- La acumulacion se escala por el maximo valor absoluto de cada fila para reducir overflow y underflow intermedios.
- NaN e infinitos en la entrada se propagan como resultados no finitos; no se sustituyen silenciosamente por valores finitos.

## Atencion escalada

- Las puntuaciones se normalizan por fila con la misma politica de softmax para NaN e infinitos.
- Las claves enmascaradas por causalidad reciben probabilidad cero cuando existe al menos una puntuacion valida.
- Una fila cuyas puntuaciones sean todas -infinito no tiene una distribucion definida y produce NaN.
- Si hay puntuaciones +infinito, el backward usa la misma distribucion uniforme para los gradientes de V y un subgradiente cero para Q/K, porque la derivada ordinaria en logits infinitos no esta definida.
- Las dimensiones de profundidad y las secuencias incompatibles se rechazan antes de calcular el resultado.

## Reducciones estadisticas

- La varianza es poblacional (ddof=0).
- Media, varianza y desviacion estandar escalan cada slice antes de acumular.
- Una media con NaN produce NaN; +infinito y -infinito simultaneos producen NaN; una sola polaridad de infinito domina la media.
- Varianza y desviacion estandar con cualquier entrada no finita producen NaN.
- La varianza puede desbordarse a infinito si el resultado matematico no cabe en el dtype; la desviacion estandar se calcula directamente para evitar desbordamiento intermedio innecesario.

## Indexacion y almacenamiento

- checked_product detecta overflow del producto de dimensiones.
- La construcción de Tensor rechaza tamaños que exceden el rango direccionable por ptrdiff_t o el máximo del contenedor antes de reservar memoria.
- Los strides negativos no están soportados; los strides válidos son no negativos y múltiplos del tamaño del elemento.
- Las vistas comparten almacenamiento y las escrituras son visibles entre aliases. contiguous() materializa una copia solo cuando la vista no es contigua.
- unravel_index rechaza índices lineales fuera de rango y broadcast_index valida rango y compatibilidad.
- Los tensores vacíos pueden tener dimensiones grandes porque no reservan elementos; no se puede indexar ningún elemento de ellos.

## Validacion pendiente

Los contratos anteriores deben seguir cubiertos por pruebas de regresion, diferencias finitas y ASan/UBSan. La existencia del contrato no implica que la implementacion haya sido validada en todos los compiladores objetivo. El workflow remoto actual ha devuelto fallos de jobs sin pasos ni logs disponibles; por tanto, no se debe interpretar ese estado como una compilacion fallida ni como una compilacion superada.
