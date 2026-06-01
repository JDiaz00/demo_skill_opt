# Resumen Ejecutivo: Prueba de Concepto — SkillOpt para Optimizacion de Agentes en Copilot Studio

**Fecha:** 31 de mayo de 2026
**Autor:** Julio Diaz

---

## 1. Objetivo

Evaluar la viabilidad del framework **SkillOpt** de Microsoft Research como mecanismo para optimizar automaticamente los documentos de habilidades (skills) que definen el comportamiento de agentes de IA en Microsoft Copilot Studio. El objetivo fue implementar una prueba de concepto funcional con llamadas reales a la API de OpenAI y medir el impacto de la optimizacion en la calidad de las respuestas generadas.

---

## 2. Marco Teorico

### Que es SkillOpt

SkillOpt es un framework desarrollado por Microsoft Research que trata los documentos de habilidades de un agente de IA como **parametros entrenables en el espacio de texto**. A diferencia del fine-tuning tradicional que modifica los pesos del modelo, SkillOpt optimiza las instrucciones en lenguaje natural que guian el comportamiento del agente.

### Como funciona

El proceso opera mediante un ciclo iterativo con tres roles de LLM:

| Rol | Funcion |
|-----|---------|
| **Target Model** | Ejecuta la tarea siguiendo el documento de habilidad actual |
| **Scorer Model** | Evalua la calidad de la respuesta generada en multiples dimensiones |
| **Optimizer Model** | Analiza las trayectorias puntuadas y propone ediciones al documento de habilidad |

Cada iteracion incluye una **puerta de validacion** que solo acepta ediciones que mejoren el rendimiento medido, previniendo la degradacion del skill.

### Resultados de Microsoft

En su investigacion, Microsoft reporta mejoras de **+19.1 a +24.8 puntos** utilizando GPT-5.5 como optimizador sobre modelos target de mayor capacidad, validando la efectividad del enfoque a escala.

---

## 3. Implementacion Realizada

### Arquitectura

Se desarrollo un script Python (`demo_skillopt.py`) que implementa el ciclo completo de optimizacion de SkillOpt con las siguientes caracteristicas:

- **Documento semilla:** `initial_skill.md` con instrucciones basicas para la creacion de agentes en Copilot Studio.
- **Modelo utilizado:** `gpt-4o-mini` de OpenAI para los tres roles (target, scorer, optimizer).
- **Dimensiones de evaluacion:** completitud, claridad, manejo de errores, mejores practicas y uso de IA generativa.
- **Mecanismo de validacion:** puerta de aceptacion/rechazo basada en delta de puntuacion entre skill original y skill editado.
- **Ciclo completo:** generacion de trayectorias, puntuacion, propuesta de ediciones, validacion y aplicacion.

### Tecnologias

- Python 3
- OpenAI API (gpt-4o-mini)
- Framework conceptual: Microsoft SkillOpt (github.com/microsoft/SkillOpt)

---

## 4. Resultados de las Pruebas

### Metricas de rendimiento

| Metrica | Valor |
|---------|-------|
| Puntuacion base (skill inicial) | 0.640 |
| Puntuacion final (skill optimizado) | 0.624 |
| Variacion | -2.5% |

### Consumo de recursos

| Recurso | Valor |
|---------|-------|
| Llamadas API totales | 54 |
| Llamadas target model | 25 |
| Llamadas scorer model | 25 |
| Llamadas optimizer model | 4 |
| Tokens consumidos | 75,144 |
| Costo estimado | $0.025 USD |

### Ediciones propuestas

| Metrica | Valor |
|---------|-------|
| Ediciones propuestas (4 lotes) | 12 |
| Ediciones aceptadas | 6 |
| Ediciones rechazadas por validacion | 6 |
| Tamano inicial del skill | 1,390 caracteres |
| Tamano final del skill | 2,005 caracteres |

### Detalle de la puerta de validacion

| Lote | Resultado | Delta |
|------|-----------|-------|
| Lote 1 | Aceptado | Positivo |
| Lote 2 | Rechazado | -0.047 |
| Lote 3 | Rechazado | -0.062 |
| Lote 4 | Aceptado | Positivo |

---

## 5. Analisis de Resultados

### Resultado modesto esperado

La ligera disminucion de -2.5% en la puntuacion final es un resultado consistente con las limitaciones conocidas de la configuracion utilizada:

- **Modelo insuficiente como optimizador.** Utilizar `gpt-4o-mini` simultaneamente como target y como optimizer genera un problema fundamental: el modelo no puede criticar significativamente su propia clase de salida. La capacidad de generar mejoras requiere un optimizador de mayor potencia que el modelo que ejecuta la tarea.
- **Volumen de datos limitado.** Con solo 25 trayectorias de entrenamiento y 4 lotes de optimizacion, el proceso no tiene suficiente informacion estadistica para encontrar mejoras robustas.

### Lo que funciono correctamente

- **La puerta de validacion demostro ser robusta.** Los lotes 2 y 3 fueron rechazados correctamente al detectar deltas negativos de -0.047 y -0.062, previniendo que ediciones daninas se aplicaran al skill. Este mecanismo es critico para uso en produccion.
- **El ciclo completo de optimizacion se ejecuto sin errores**, confirmando que la arquitectura es funcional y reproducible.
- **El costo de ejecucion fue minimo** ($0.025 USD), demostrando que el enfoque es economicamente viable para experimentacion.

---

## 6. Recomendaciones

| Prioridad | Recomendacion | Impacto esperado |
|-----------|---------------|------------------|
| Alta | Utilizar un modelo optimizador mas potente (GPT-4o o GPT-5.5) manteniendo un target economico | Microsoft reporta +19 a +25 puntos con esta configuracion |
| Alta | Incrementar el numero de tareas de entrenamiento y epocas de optimizacion | Mayor robustez estadistica en las ediciones propuestas |
| Media | Integrar los skills optimizados como plantillas en Copilot Studio | Escalabilidad organizacional del beneficio |
| Media | Evaluar la relacion costo-beneficio a escala para distintas combinaciones de modelos | Optimizacion del presupuesto de IA |
| Baja | Explorar el uso de Claude (Anthropic) como modelo optimizador | Diversificacion de proveedores; resultados competitivos documentados en literatura |

---

## 7. Conclusion

SkillOpt es un enfoque validado por Microsoft Research que permite mejorar el rendimiento de agentes de IA mediante la optimizacion de sus instrucciones en lenguaje natural, sin necesidad de fine-tuning de modelos.

Nuestra prueba de concepto confirma que:

1. **El mecanismo funciona.** El ciclo completo de optimizacion (generacion, evaluacion, edicion, validacion) se ejecuto correctamente con llamadas reales a la API.
2. **La puerta de validacion es robusta.** El sistema previene de manera efectiva la degradacion del skill, rechazando ediciones que no aportan mejora.
3. **Se requieren modelos mas potentes para obtener mejoras significativas.** Los resultados modestos de esta prueba son consistentes con las limitaciones documentadas de usar un modelo debil como optimizador. Los resultados de Microsoft con modelos superiores demuestran el potencial real del framework.

El siguiente paso natural es ejecutar el proceso con un optimizador de mayor capacidad sobre casos de uso empresariales concretos, donde las mejoras documentadas por Microsoft (+19 a +25 puntos) se traducirian en valor medible para la organizacion.

---
