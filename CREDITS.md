# Créditos

## Movimiento de bateo y de pitcheo

`src/data/bateo.ts` y `src/data/pitcheo.ts` son material adaptado de **OpenBiomechanics Project**,
de Driveline Baseball Research and Development (https://www.openbiomechanics.org,
https://github.com/drivelineresearch/openbiomechanics).

- Licencia: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Uso no comercial, con
  atribución, y lo adaptado se comparte con la misma licencia. Por eso esos dos archivos llevan su propia
  licencia, aparte del resto del código.
- Los autores prohíben el uso de esos datos a empleados, contratistas o accionistas significativos de
  organizaciones deportivas profesionales y de firmas de análisis financiero.
- Cambios hechos: se filtraron, se escalaron al tamaño de los personajes, se les quitó la pendiente del
  montículo, se remuestrearon y se reflejaron los zurdos. Los datos originales no están en este repositorio.
- Si algún día este juego se vende, esos dos archivos hay que reemplazarlos o licenciarlos aparte.

Cita, tal como la piden sus autores: Driveline Baseball Research and Development y Kyle Boddy.
*The OpenBiomechanics Project (OBP)*. Conjunto de datos. https://openbiomechanics.org

## Movimiento de la banca, los fildeadores, las reacciones y el gentío

`src/data/gente.ts` y el movimiento que viene dentro de `public/assets/gente/gentio.glb` salen de la base de datos de captura de movimiento de Carnegie Mellon University,
de uso libre. Reconocimiento, tal como lo piden:

> The data used in this project was obtained from mocap.cs.cmu.edu.
> The database was created with funding from NSF EIA-0196217.

Conversión a BVH de Bruce Hahne (cgspeed.com). Cambios hechos: tramos escogidos, filtrados, con los pies
clavados al piso, escalados a un cuerpo común y remuestreados. Los datos originales no están en este repositorio.

## Lo demás

- Personajes y ropa: `public/assets/chars/CREDITS.md`
- El gentío: `public/assets/gente/CREDITS.md`
- Escenario: `public/assets/stage/lasminas/CREDITS.md`
- Música, efectos y voces: `public/assets/audio/CREDITS.md`
- Tipografías: paquetes de Fontsource, cada una con su licencia abierta.
- Motor de render: three.js, licencia MIT.

Las marcas de cerveza, los personajes y los nombres de los lanzamientos son inventados.
