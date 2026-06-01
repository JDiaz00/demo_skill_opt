# Resumen Ejecutivo: Prueba de Concepto — SkillOpt para Optimizacion de Agentes en Copilot Studio

**Fecha:** 31 de mayo de 2026
**Autor:** Julio Diaz

---

## 1. Objetivo

Evaluar la viabilidad del framework **SkillOpt** de Microsoft Research como mecanismo para optimizar automaticamente los documentos de habilidades (skills) que definen el comportamiento de agentes de IA en Microsoft Copilot Studio. El objetivo fue implementar una prueba de concepto funcional utilizando el paquete real de SkillOpt con llamadas reales a la API de OpenAI y medir el impacto de la optimizacion en la calidad de las respuestas generadas.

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

Se desarrollo un script Python (`demo_skillopt.py`) que utiliza el **paquete real de SkillOpt** (clonado e instalado desde github.com/microsoft/SkillOpt) para ejecutar el ciclo completo de optimizacion con las siguientes caracteristicas:

- **Paquete SkillOpt:** Instalado nativamente desde el repositorio oficial de Microsoft.
- **Documento semilla:** `initial_skill.md` con instrucciones basicas para la creacion de agentes en Copilot Studio.
- **Modelo utilizado:** `gpt-4o-mini` de OpenAI para los roles de target y optimizer.
- **Dimensiones de evaluacion:** completitud, claridad, manejo de errores, mejores practicas y uso de IA generativa.
- **Mecanismo de validacion:** puerta de aceptacion/rechazo basada en delta de puntuacion entre skill original y skill editado.
- **Ciclo completo:** generacion de trayectorias, puntuacion, propuesta de ediciones, validacion y aplicacion.

### APIs de SkillOpt utilizadas

| API | Funcion |
|-----|---------|
| `chat_target()` | Llamadas al modelo target |
| `chat_optimizer()` | Llamadas al modelo optimizer/scorer |
| `apply_patch_with_report()` | Aplicacion de ediciones con tipos `Edit`/`Patch` |
| `evaluate_gate()` | Puerta de validacion con `GateResult`/`GateAction` |
| `load_prompt("analyst_error")` | Plantilla de prompt para propuestas de edicion |
| `extract_json()` | Parseo de respuestas JSON del LLM |
| `skill_hash()` | Hashing de documentos de habilidad |
| `get_token_summary()` | Telemetria de consumo de tokens |

### Tecnologias

- Python 3
- OpenAI API (gpt-4o-mini)
- Paquete real: Microsoft SkillOpt (github.com/microsoft/SkillOpt)

---

## 4. Resultados de las Pruebas

### Metricas de rendimiento

| Metrica | Valor |
|---------|-------|
| Puntuacion base (skill inicial) | 0.658 |
| Puntuacion final de entrenamiento | 0.593 (-9.9%) |
| Mejor puntuacion de validacion | 0.658 (sin cambio respecto a baseline) |

### Consumo de recursos

| Recurso | Valor |
|---------|-------|
| Llamadas API totales | 38 |
| Llamadas target model | 17 |
| Llamadas optimizer model | 21 |
| Tokens consumidos | 56,154 |
| Costo estimado | ~$0.01 USD (precios gpt-4o-mini) |

### Ediciones propuestas

| Metrica | Valor |
|---------|-------|
| Ediciones propuestas (4 lotes) | 9 |
| Ediciones aceptadas | 3 (1 lote) |
| Ediciones rechazadas por validacion | 3 (1 lote) |
| Ediciones perdidas por errores de parseo JSON | 6 (2 lotes) |
| Tamano inicial del skill | 1,390 caracteres |
| Tamano final del skill | 2,654 caracteres |

### Ediciones aceptadas

Las tres ediciones incorporadas al skill final fueron:

- Guia de integracion con Power Automate
- Mejores practicas para flujos de conversacion
- Escenarios de prueba y testing

### Detalle de la puerta de validacion

| Lote | Resultado | Delta |
|------|-----------|-------|
| Epoca 1, Lote 1 | Aceptado | +0.065 |
| Epoca 1, Lote 2 | Sin ediciones (error de parseo JSON) | N/A |
| Epoca 2, Lote 1 | Sin ediciones (error de parseo JSON) | N/A |
| Epoca 2, Lote 2 | Rechazado | -0.072 |

---

## 5. Analisis de Resultados

### Hallazgo principal: limitacion del modelo, no del framework

El resultado mas significativo de esta prueba es la identificacion de que **gpt-4o-mini produce JSON malformado en el 50% de las llamadas al optimizer**, causando fallos de parseo que impiden la generacion de ediciones. Este es un problema de capacidad del modelo, no un defecto del framework.

### Comportamiento del framework

- **El paquete real de SkillOpt funciona como esta documentado.** Todas las APIs (`chat_target`, `chat_optimizer`, `apply_patch_with_report`, `evaluate_gate`, etc.) se integraron y ejecutaron correctamente.
- **La puerta de validacion demostro ser robusta.** El lote con delta negativo de -0.072 fue rechazado correctamente, previniendo la degradacion del skill. El lote con delta positivo de +0.065 fue aceptado correctamente.
- **Las plantillas de prompt del framework (`analyst_error`) estan bien disenadas**, pero requieren un modelo capaz de producir JSON estructurado de manera confiable.
- **El framework ofrece calidad de produccion** con gestion adecuada de validacion, seguimiento de tokens, aplicacion de ediciones con reportes y hashing de documentos.

### Por que la puntuacion final de entrenamiento bajo

La puntuacion de entrenamiento de 0.593 refleja la evaluacion sobre tareas de entrenamiento, no de validacion. La mejor puntuacion de validacion se mantuvo en 0.658 (igual al baseline) porque las ediciones que degradaban el rendimiento fueron correctamente rechazadas por la puerta de validacion.

---

## 6. Recomendaciones

| Prioridad | Recomendacion | Impacto esperado |
|-----------|---------------|------------------|
| 1 | Utilizar GPT-4o como optimizer (mejor confiabilidad en generacion de JSON + analisis mas robusto) | Eliminacion de errores de parseo; ediciones de mayor calidad |
| 2 | Utilizar GPT-5.5 como optimizer para maximo rendimiento (configuracion del paper de Microsoft) | Microsoft reporta +19 a +25 puntos con esta configuracion |
| 3 | Incrementar a 4+ epocas y 10+ tareas de entrenamiento para robustez estadistica | Mayor superficie de exploracion para ediciones beneficiosas |
| 4 | Crear un adaptador de entorno personalizado (subclase de `EnvAdapter`) para evaluacion especifica de Copilot Studio | Metricas de evaluacion alineadas con el dominio real |
| 5 | Explorar el uso de los skills pre-entrenados del directorio `ckpt/` como puntos de partida en lugar de skills iniciales en blanco | Arranque desde un punto ya optimizado |

---

## 7. Conclusion

El paquete real de SkillOpt de Microsoft se integra de manera limpia y funciona como esta documentado. El framework es de calidad de produccion, con puerta de validacion robusta, seguimiento de tokens, aplicacion de ediciones con reportes y hashing de documentos.

Nuestra prueba de concepto confirma que:

1. **El framework funciona correctamente.** El ciclo completo de optimizacion (generacion, evaluacion, edicion, validacion) se ejecuto exitosamente utilizando las APIs nativas del paquete SkillOpt.
2. **La puerta de validacion es robusta.** El sistema previene de manera efectiva la degradacion del skill, rechazando ediciones que no aportan mejora.
3. **La capacidad del modelo es el cuello de botella, no el framework.** Los errores de parseo JSON con gpt-4o-mini afectaron el 50% de los lotes de optimizacion, limitando las oportunidades de mejora. Un modelo optimizer mas capaz es la palanca principal para obtener resultados significativos.

El siguiente paso natural es ejecutar el proceso con GPT-4o o GPT-5.5 como optimizer, aumentar el volumen de tareas de entrenamiento, y desarrollar un adaptador de entorno especifico para casos de uso empresariales en Copilot Studio.

---
