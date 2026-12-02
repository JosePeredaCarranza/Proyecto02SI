# Guía de anotación v1 - tickets reales de soporte

Responsable: equipo del proyecto. Preparada el 18-11-2026.
Estado: propuesta operativa con referencia humana histórica; pendiente de
confirmación y revisión cruzada del equipo.

## Tarea y unidad

Clasificar el texto de un ticket de soporte en uno de cuatro servicios. La unidad
es un ticket original de Zenodo, nunca una variante generada para aumentar el
conteo. La entrada contiene la petición del usuario, sin respuesta del agente,
etiqueta fuente, explicación de un profesor ni resultado de resolución.
Las descripciones pueden ser solicitudes, no solo incidentes: el corpus real
incluye altas, bajas, permisos, instalaciones y fallos. El título preciso es
**clasificación de tickets de soporte por servicio**.

Se conservan las etiquetas históricas Active Directory, Fileservice, O365 y
Software como A/B/C/D. No se afirma que las otras tres categorías del corpus
no existan: Computer-Services, EOL y Support general quedan fuera del estudio.
El sistema futuro solo deberá evaluarse dentro de este alcance.

## A - Identidad y cuentas de dominio

Incluye cuentas de Windows/Active Directory, altas y bajas de usuarios, cuentas
bloqueadas, contraseñas de dominio, OU, grupos de AD y privilegios de identidad.
Excluye permisos explícitos a carpetas (B), funcionamiento de Outlook/Skype (C)
y autenticación propia de una aplicación como Okta o Citrix (D).
Una VPN mencionada como canal no convierte un cambio de contraseña en una tarea de redes.

Tres casos frontera reales del entrenamiento:

| ID | Texto adaptado | Criterio y observación |
|---|---|---|
| ZEN-7500 | Cambio de contraseña a través de VPN | La operación es contraseña; VPN es el canal. Etiqueta histórica A. |
| ZEN-1176 | Crear usuario, acceso corporativo y cuenta de correo para nuevo empleado... | Alta integral de identidad, no solo una incidencia del buzón. Etiqueta histórica A. |
| ZEN-1023 | Nueva dirección de correo electrónico | Históricamente A; aislado es ambiguo frente a C. Requiere discusión, no una regla por palabra. |

## B - Archivos y carpetas compartidas

Incluye unidades compartidas J:/R:/Z:, permisos de lectura/escritura sobre carpetas,
recuperación de archivos del servidor, carpetas ausentes y acceso a recursos de
archivos. Excluye identidad de dominio sin recurso de archivos (A), buzones y
documentos propios de aplicaciones Microsoft 365 (C), instalación de aplicaciones (D).
La mención de una unidad compartida no demuestra por sí sola una caída de la red.

Tres casos frontera reales del entrenamiento:

| ID | Texto adaptado | Criterio y observación |
|---|---|---|
| ZEN-1128 | Acceso a la carpeta J:/REPOSITORIO e instalación del programa DANFEview | Solicitud multicausa; la fuente la asignó a Fileservice. Revisar cuál es el objeto principal. |
| ZEN-1245 | Recuperar crapetas y archivos de computador | Recuperación de archivos; se conserva el error original «crapetas». Etiqueta histórica B. |
| ZEN-1866 | Se necesitan derechos de administrador para [LOCATION] | Históricamente B, pero falta el recurso; es un caso de contexto insuficiente, no un ejemplo inequívoco. |

## C - Correo y colaboración Microsoft 365

Incluye correo, Outlook, buzones compartidos, calendario, Skype/Teams, OneDrive,
Word/Excel y otras aplicaciones Office. Se usa Microsoft 365 como nombre actual
del servicio; la etiqueta histórica del corpus es O365 y hay productos antiguos.
Excluye altas integrales de dominio (A), servidores de archivos compartidos (B) y
aplicaciones ajenas a este servicio (D).

Tres casos frontera reales del entrenamiento:

| ID | Texto adaptado | Criterio y observación |
|---|---|---|
| ZEN-941 | no puede entrar al correo | La operación afecta correo; no implica necesariamente contraseña de dominio. Etiqueta histórica C. |
| ZEN-1034 | Instalación de Microsoft Visio | Aunque es instalación, el producto pertenece al servicio Office en la anotación histórica. |
| ZEN-959 | El teléfono no carga el correo | Se describe correo en un teléfono; no hay evidencia de fallo físico. Etiqueta histórica C. |

## D - Software y aplicaciones generales

Incluye instalación/configuración/actualización de software, aplicaciones de
negocio, Citrix, Okta, certificados de aplicaciones y agentes de seguridad.
Excluye identidad de dominio explícita (A), recursos de archivos (B) y aplicaciones
de Microsoft 365 (C), según las reglas operativas de esta revisión.

Tres casos frontera reales del entrenamiento:

| ID | Texto adaptado | Criterio y observación |
|---|---|---|
| ZEN-746 | El inicio de sesión mediante Okta no funciona | Autenticación de una aplicación concreta; fuente Software, no Active Directory. |
| ZEN-981 | Aplicación BarTender (aplicación de impresión) | El objeto es una aplicación; no se infiere daño de impresora. Fuente Software. |
| ZEN-861 | no tengo outlook | La etiqueta histórica es D, aunque el criterio operativo apunta a C. Posible ruido de anotación que debe registrarse. |

## Resolución de dudas y ruido de la fuente

1. Leer el texto completo y localizar la petición principal y el servicio explícito.
2. Usar las inclusiones anteriores; no elegir por una palabra aislada ni inferir
   una causa que no figure en la entrada.
3. Si hay dos solicitudes, elegir la principal solo cuando se pueda justificar.
   Registrar la segunda en observaciones; si tienen el mismo peso, discutir el caso.
4. Si faltan datos, dejar pendiente la anotación y escribir «contexto insuficiente».
   No existe una quinta clase de entrenamiento ni se fuerza una certeza ficticia.
5. Los anotadores trabajan independientemente sin ver la etiqueta fuente. Después
   comparan decisiones y documentan la adjudicación. Se conserva siempre el
   valor original en `provenance.csv`, incluso cuando el equipo decida corregirlo.

El corpus original no proporciona un manual de adjudicación completo ni votos
individuales de sus tres profesionales. Algunas categorías se solapan y hay
etiquetas históricas inconsistentes con estas reglas. Por eso los valores actuales
de `etiqueta_humana` en val/test son referencias de origen, no evidencia de una
nueva anotación española del equipo. Las reglas anteriores son una propuesta
operativa para esa nueva revisión; no describen con certeza la política interna
de la empresa. No se evaluarán modelos antes de resolver y cerrar esta revisión.

## Texto, idioma y particiones

- Se conserva íntegro el original en los CSV descargados y se enlaza por ID/hash.
- Se retiran avisos de reenvío del sistema y se normalizan espacios para deduplicar.
- Se adaptan los textos al español y se ocultan identificadores residuales. Se
  mantienen productos, acrónimos y marcadores sin añadir causas ni soluciones.
  El procedimiento se documenta en [Atribución y cambios](ATTRIBUTION.md).
- La traducción puede colapsar expresiones distintas; los textos normalizados
  repetidos se descartan y se sustituyen por otros IDs reales.
- Las familias detectadas de textos similares se asignan completas a un solo
  split. Los controles combinan similitud de caracteres y reglas semánticas
  explícitas; no garantizan que se hayan encontrado todas las paráfrasis.
- Las particiones 200/40/80 se fijaron antes de consultar un profesor o entrenar.
  No son las particiones originales de Zenodo ni un benchmark comparable al suyo.

Se documentan las adaptaciones de texto y se verifica la procedencia de sus
insumos. Los nombres de revisores y sus actuaciones deben corresponder a personas
que hayan revisado el material.
