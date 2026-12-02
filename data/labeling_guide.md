# Guía de anotación de tickets

Clasifica el ticket por el servicio responsable de la **solicitud principal**. Usa el texto del usuario.

| Código | Servicio | Qué cubre |
| --- | --- | --- |
| A | Identidad y cuentas de dominio | Windows, Active Directory, altas y bajas de usuarios, grupos, contraseñas de dominio y desbloqueos. |
| B | Archivos y carpetas compartidas | Unidades de red, permisos sobre carpetas y recuperación de archivos del servidor. |
| C | Correo y colaboración Microsoft 365 | Correo, buzones, calendario, Outlook, Skype, Teams, OneDrive y aplicaciones de Office. |
| D | Software y aplicaciones generales | Instalación, configuración y fallos de otros programas, como Citrix, Okta o agentes de seguridad. |

## Casos frontera del entrenamiento

| ID | Referencia original | Criterio |
| --- | :---: | --- |
| ZEN-7500 | A | La solicitud es cambiar la contraseña. La VPN es el canal. |
| ZEN-1176 | A | El correo es parte del alta integral de un usuario corporativo. |
| ZEN-1023 | A | «Nueva dirección de correo» admite A o C según el alcance del alta. |
| ZEN-1128 | B | Se piden acceso a una carpeta e instalación de un programa. Identifica qué solicitud predomina. |
| ZEN-1245 | B | Se pide recuperar carpetas y archivos. |
| ZEN-1866 | B | «Derechos de administrador» requiere identificar el recurso. |
| ZEN-941 | C | El servicio afectado es el correo. |
| ZEN-1034 | C | Microsoft Visio se incluye en Office, incluso al pedir su instalación. |
| ZEN-959 | C | El fallo descrito afecta al correo en el teléfono. |
| ZEN-746 | D | El inicio de sesión pertenece a Okta. |
| ZEN-981 | D | BarTender es la aplicación de impresión que se solicita. |
| ZEN-861 | D | La guía asigna Outlook a C. Es un desacuerdo con la categoría original. |

Si aparecen dos pedidos, elige el principal cuando el texto lo permita y registra el otro en observaciones. Si falta el dato decisivo, deja la etiqueta en blanco y anota «contexto insuficiente». Conserva la categoría original en [procedencia](provenance.csv). El tratamiento del texto se describe en [Atribución](ATTRIBUTION.md).
