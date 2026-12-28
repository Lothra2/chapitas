// La luz de una hoja. Es fina, el sol la atraviesa y casi no brilla: por el lado de la sombra se ve
// encendida por dentro. El modelo de siempre la trata como una lamina de plastico, le pone el reflejo
// del cielo encima y la copa entera sale lavada.

import * as THREE from 'three/webgpu';
import { normalView, normalViewGeometry, positionViewDirection, diffuseContribution, specularColor, specularColorBlended, specularF90, float, max, vec3 } from 'three/tsl';

type Node = any;

/** Como se alumbran las hojas de un lugar. */
export interface HojasJson {
  /** Cuanto del sol devuelve la cara alumbrada: 1 es todo lo que le llega. */
  frente?: number;
  /** Cuanto del sol la atraviesa y se ve del otro lado. */
  paso?: number;
}

class LuzDeHoja extends (THREE as any).PhysicalLightingModel {
  constructor(
    private frente: number,
    private paso: number,
  ) {
    super();
  }

  direct({ lightDirection, lightColor, reflectedLight }: { lightDirection: Node; lightColor: Node; reflectedLight: Node }): void {
    const nl: Node = (normalView as Node).dot(lightDirection);
    // Una copa no tiene un borde de sombra: la luz le da la vuelta un poco.
    const cara: Node = nl.add(0.25).div(1.25).clamp(0, 1).mul(this.frente);
    const contra: Node = (positionViewDirection as Node).negate().dot(lightDirection).clamp(0, 1).pow(4);
    const detras: Node = nl.mul(-0.6).add(0.4).clamp(0, 1).add(contra).mul(this.paso);
    const c: Node = diffuseContribution as Node;
    // Lo que sale del otro lado ya paso por la hoja y viene con mas color.
    const filtrada: Node = c.mul(c.div(max(max(c.r, c.g), max(c.b, float(0.001)))).sqrt());
    reflectedLight.directDiffuse.addAssign(lightColor.mul(c.mul(cara).add(filtrada.mul(detras))).mul(1 / Math.PI));
  }

  indirectSpecular(): void {}

  ambientOcclusion(): void {}
}

/** Cada hoja usa la normal que trae, que mira hacia afuera de su copa, se vea por la cara que se vea: la copa se alumbra entera y no carta por carta. */
export function luzDeHojas(mat: any, h: HojasJson): void {
  mat.normalNode = normalViewGeometry;
  mat.setupLightingModel = () => new LuzDeHoja(h.frente ?? 0.8, h.paso ?? 0.35);
  sinBrillo(mat);
}

/** Un cesped visto de refilon no espeja el cielo: las puntas de la grama lo tapan. */
export function sinBrillo(mat: any): void {
  mat.setupSpecular = () => {
    (specularColor as Node).assign(vec3(0));
    (specularColorBlended as Node).assign(vec3(0));
    (specularF90 as Node).assign(0);
  };
}
