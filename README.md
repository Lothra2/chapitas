# Chapitas

El béisbol de la calle venezolana, en 3D y en el navegador. Se lanza una chapa de botella, se batea con un palo de escoba y la zona de strike es la boca de una gavera.

**Se juega aquí: https://lothra2.github.io/chapitas/**

| | |
| :-: | :-: |
| ![Las Minas de Baruta](public/assets/stage/lasminas/foto.webp) | ![Escuela de Petróleo](public/assets/stage/ucv/foto.webp) |
| **Las Minas de Baruta.** Atardecer entre casas. A los zapatos del cable: jonrón con ñapa. | **Escuela de Petróleo.** De tarde, detrás del edificio. A los pipotes: doble. Al balancín: jonrón con ñapa. |
| ![La Parroquia Universitaria](public/assets/stage/parroquia/foto.webp) | ![La Cancha de Honor](public/assets/stage/honor/foto.webp) |
| **La Parroquia Universitaria.** Viernes en la noche, entre carros con música. En la maleta abierta: doble. | **La Cancha de Honor.** Al prender las luces. Al arco del fondo: golazo, jonrón con ñapa. |

## Cómo se juega

Tres strikes es out, cuatro bolas es base y tres outs cambian. Lo que vale el batazo lo dicen las rayas de tiza del piso, y cada lugar pone su regla. Se juega a 3, 5, 7 o 9 innings, contra la máquina o entre dos en el mismo teléfono.

| | Con el dedo | Con teclado y ratón |
| :-- | :-- | :-- |
| **Pitchear** | Escoge la carta, arrastra para apuntar, hala LANZA y suelta cuando cierre el aro | Flechas para apuntar, `Q` y `E` cambian el pitcheo, espacio se mantiene y se suelta |
| **Batear** | Lleva la mira al punto rojo y toca BATEA cuando el aro se cierre sobre ella | El ratón apunta, clic izquierdo o espacio batea, clic derecho o `X` tira el palazo |
| **Atajar** | Lleva la mano al aro y déjala ahí | El ratón lleva la mano |

La cámara lenta al batear y atajar con la mano se quitan antes de jugar o en Ajustes.

## Abrirlo en tu computadora

Hace falta [Node](https://nodejs.org) 22 o más nuevo.

```bash
npm install
npm run dev
```

Eso da una dirección. Desde un teléfono en el mismo wifi se abre con la que sale como `Network`.

## Ponerlo como página web

**GitHub Pages**

En este repositorio ya está prendido. En una copia tuya:

1. En el repositorio: Settings, Pages, y en Source escoge **GitHub Actions**.
2. En la pestaña Actions escoge **Página web** y dale a **Run workflow**.
3. A los pocos minutos queda en `https://<usuario>.github.io/<repositorio>/`. De ahí en adelante se actualiza solo con cada cambio en `main`. Antes corre las pruebas: si una falla, la página se queda como estaba.

**Netlify**

Se conecta el repositorio y ya. `netlify.toml` trae la configuración.

**Donde sea**

`npm run build` deja la página completa en `dist`. Son archivos sueltos, sirven en cualquier parte y también dentro de una subcarpeta.

### Jugar en línea

Ninguna de esas dos trae el servidor que pasa las jugadas de un teléfono al otro. Ese vive en `server` y corre en Cloudflare junto con la página:

```bash
VITE_RELEVO=wss://<tu-dominio> npm run build
npx wrangler deploy -c server/wrangler.toml
```

Para probarlo en la casa, sin cuenta de nada: `npm run relay` y se abre el juego con `?relevo=ws://<ip-de-la-computadora>:8787`.

## Por dentro

- `src/sim`: la física, el pitcheo, el bateo, las reglas y la máquina. No sabe nada de la pantalla y siempre da el mismo resultado con la misma semilla.
- `src/gfx`: la imagen, con [three.js](https://threejs.org). WebGPU si el navegador puede, y si no WebGL2.
- `src/game`: el partido, las cámaras, la cámara lenta y las ayudas.
- `src/audio`: la música, los efectos y los gritos.
- `src/net`: el juego en línea.
- `tools`: lo que arma los lugares, los personajes, la gente y el sonido.

`npm test` corre las pruebas.

## Créditos y licencias

Todo está en [CREDITS.md](CREDITS.md). Parte del movimiento de los jugadores sale de datos con licencia **CC BY-NC-SA 4.0**: el juego se puede compartir gratis, pero no vender. Para venderlo hay que cambiar esos datos.

Las marcas, los personajes y los nombres de los pitcheos son inventados.
