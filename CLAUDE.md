# Chapitas

Juego de béisbol callejero en 3D. Qué es, cómo se corre y dónde está cada cosa: `README.md`.

## Publicar

`main` es la página pública: https://lothra2.github.io/chapitas/

- **Cada mejora terminada se pasa a `main` sin volver a preguntar.** Lo pidió el dueño del juego el 28 de diciembre de 2026, para no tener que aprobarlo cada vez.
- Se trabaja en la rama de la sesión y se pasa con `git push origin HEAD:main`. Nunca con `--force`: si `main` trae algo nuevo, primero se baja y se mezcla.
- Antes de pasarla: `npx tsc --noEmit`, `npm test` y el juego abierto en un navegador, sin errores en la consola.
- Después: ver que la acción **Página web** termine bien y que la dirección abra. La acción vuelve a correr las pruebas, y si una falla la página se queda como estaba.
- Lo que esté a medias se queda en su rama. Esa página la usa gente.

## Lo que no puede pasar

- El repositorio es público. No se sube nada de lo que está en `.gitignore`. Ahí está el personaje con la cara del dueño, `public/assets/chars/yo.glb`: sin ese archivo el juego usa otro solo.
- No se quitan los créditos de `CREDITS.md`. Parte del movimiento es CC BY-NC-SA 4.0: se comparte gratis, no se vende.
- Marcas, equipos, canciones y personajes son inventados. Nada de logos, artistas ni obras reales.
- Si cambia lo que viaja entre dos teléfonos, o el resultado de una jugada con la misma semilla, se sube `PROTOCOL` en `src/net/session.ts`.

## Costumbres del código

- Comentarios sin tildes y en español. Lo que lee quien juega, en venezolano y con sus tildes.
- `src/sim` no toca la pantalla ni usa `Math.random`: el juego en línea depende de que dos aparatos saquen lo mismo.
