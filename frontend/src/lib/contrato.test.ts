// Contrato del dashboard (T1b): fallback ↔ JSON del resumen, coste C3 ↔ fixture de Python y formato.
// Se ejecuta con `node --test --experimental-strip-types` (Node 22+), sin dependencias nuevas:
// solo `node:test`, `node:assert/strict` y `node:fs`. Sintaxis compatible con Node 22: sin `enum`,
// sin parameter properties y con imports que terminan en `.ts`.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { FALLBACK_SUMMARY } from "../data/fallbackSummary.ts";
import { formatDaysSinceLastSale } from "./format.ts";
import { policyCosts } from "./policyCost.ts";

const AQUI = dirname(fileURLToPath(import.meta.url));
const RESUMEN = join(AQUI, "../../../docs/resultados/resumen_backtesting.json");
const FIXTURE = join(AQUI, "policyCost.fixture.json");

// Tolerancia en euros frente al C3 de Python (CA4).
const TOLERANCIA_EUR = 0.01;

interface FixtureEsperado {
  policy: string;
  cat_id: string;
  stockout: number;
  overstock: number;
  cost: number;
}

interface Fixture {
  sweep: Parameters<typeof policyCosts>[0];
  supuestos: Record<string, { stockout_margin: number; overstock_rate: number; tau: number }>;
  esperado: FixtureEsperado[];
}

function leerJson<T>(ruta: string): T {
  return JSON.parse(readFileSync(ruta, "utf8")) as T;
}

// CA2: el respaldo sin API es exactamente el JSON versionado del resumen.
test("FALLBACK_SUMMARY es igual al JSON del resumen", () => {
  const resumen = leerJson<unknown>(RESUMEN);
  assert.deepStrictEqual(FALLBACK_SUMMARY, resumen);
});

// Negativo: una cifra cambiada en el respaldo tiene que hacer fallar la comparación.
test("un cambio de una cifra en el respaldo hace fallar la comparación", () => {
  const resumen = leerJson<typeof FALLBACK_SUMMARY>(RESUMEN);
  const mutado = structuredClone(resumen);
  mutado.models[0].wape.W1 = mutado.models[0].wape.W1 + 0.0001;
  assert.throws(() => assert.deepStrictEqual(FALLBACK_SUMMARY, mutado), /AssertionError/);
});

// CA4: policyCosts reproduce el C3 de Python (fixture generado con coste.py) para 2 categorías.
const fixture = leerJson<Fixture>(FIXTURE);

for (const cat of ["FOODS", "HOBBIES"]) {
  test(`policyCosts reproduce el C3 de Python para ${cat}`, () => {
    const supuesto = fixture.supuestos[cat];
    const costes = policyCosts(fixture.sweep, cat, supuesto.stockout_margin, supuesto.overstock_rate);
    const esperados = fixture.esperado.filter((e) => e.cat_id === cat);
    assert.equal(costes.length, esperados.length);
    for (const esperado of esperados) {
      const obtenido = costes.find((c) => c.policy === esperado.policy);
      assert.ok(obtenido, `falta la política ${esperado.policy}`);
      assert.ok(Math.abs(obtenido.stockout - esperado.stockout) <= TOLERANCIA_EUR, `stockout ${esperado.policy}`);
      assert.ok(Math.abs(obtenido.overstock - esperado.overstock) <= TOLERANCIA_EUR, `overstock ${esperado.policy}`);
      assert.ok(Math.abs(obtenido.cost - esperado.cost) <= TOLERANCIA_EUR, `cost ${esperado.policy}`);
    }
  });
}

test("una categoría inexistente devuelve lista vacía", () => {
  const costes = policyCosts(fixture.sweep, "NO_EXISTE", 0.3, 0.1);
  assert.deepStrictEqual(costes, []);
});

test("un sweep sin filas devuelve lista vacía", () => {
  const vacio = { ...fixture.sweep, rows: [] };
  assert.deepStrictEqual(policyCosts(vacio, "FOODS", 0.3, 0.1), []);
});

// CA6: texto de días sin venta.
test("formatDaysSinceLastSale(null) indica que nunca ha vendido", () => {
  assert.equal(formatDaysSinceLastSale(null), "Nunca ha vendido");
});

test("formatDaysSinceLastSale(12) mantiene el texto de siempre", () => {
  assert.equal(formatDaysSinceLastSale(12), "12 días");
});
