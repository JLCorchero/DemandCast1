import type { BacktestSummary } from "../types/api";

// Copia estática de docs/resultados/resumen_backtesting.json para carga instantánea (0 ms)
// mientras la API en Azure despierta del arranque en frío; se reemplaza si GET /summary responde.
// Copia exacta del JSON (sin redondear): el test `frontend/src/lib/contrato.test.ts` la compara con deepStrictEqual.
export const FALLBACK_SUMMARY: BacktestSummary = {
  generated_on: "2026-11-28",
  windows: [
    "W1",
    "W2",
    "W3",
    "W4"
  ],
  models: [
    {
      model: "lightgbm_direct",
      wape: {
        W1: 0.7351113459063553,
        W2: 0.7270951795731123,
        W3: 0.7242248254102674,
        W4: 0.714744733471051,
        mean: 0.7252940210901966
      },
      mae: {
        W1: 1.0580401796551429,
        W2: 1.0666935630044279,
        W3: 1.0854634720443561,
        W4: 1.1221321524222452,
        mean: 1.083082341781543
      },
      rmse: {
        W1: 2.2130882238775462,
        W2: 2.0971004528986565,
        W3: 2.1364447851534676,
        W4: 2.189402979088611,
        mean: 2.15900911025457
      },
      cost_eur: {
        W1: 63525.96322478416,
        W2: 63279.339768438345,
        W3: 63299.526624849095,
        W4: 68491.90458259432,
        mean: 64649.18355016648
      },
      stockout_eur_mean: 54850.84711471517,
      overstock_eur_mean: 9798.336435451307
    },
    {
      model: "lightgbm_lag28",
      wape: {
        W1: 0.7609848646199989,
        W2: 0.7453347321140464,
        W3: 0.7356061249900605,
        W4: 0.7290933340801352,
        mean: 0.7427547639510603
      },
      mae: {
        W1: 1.0952797387240374,
        W2: 1.0934521137885473,
        W3: 1.1025216900518109,
        W4: 1.144659112512635,
        mean: 1.1089781637692577
      },
      rmse: {
        W1: 2.227773403055363,
        W2: 2.1515568149858817,
        W3: 2.134618525075307,
        W4: 2.2375843906422213,
        mean: 2.1878832834396933
      },
      cost_eur: {
        W1: 64437.493750736256,
        W2: 64456.19806235746,
        W3: 64963.44928378813,
        W4: 70029.93412830889,
        mean: 65971.76880629768
      },
      stockout_eur_mean: 55879.50805003874,
      overstock_eur_mean: 10092.260756258942
    },
    {
      model: "moving_average_28",
      wape: {
        W1: 0.7468401383246163,
        W2: 0.7525658076334344,
        W3: 0.7454629696824219,
        W4: 0.7478075598151401,
        mean: 0.7481691188639031
      },
      mae: {
        W1: 1.074921341545053,
        W2: 1.1040605484568375,
        W3: 1.1172950649594047,
        W4: 1.1740399997322641,
        mean: 1.1175792386733898
      },
      rmse: {
        W1: 2.23391801066623,
        W2: 2.276655042493003,
        W3: 2.2604548717460875,
        W4: 2.347204079078364,
        mean: 2.2795580009959213
      },
      cost_eur: {
        W1: 63847.32548571429,
        W2: 64736.15434642857,
        W3: 67614.935825,
        W4: 71101.83598571428,
        mean: 66825.06291071427
      },
      stockout_eur_mean: 56705.84848214286,
      overstock_eur_mean: 10119.21442857143
    },
    {
      model: "seasonal_naive_7",
      wape: {
        W1: 0.8733497208159012,
        W2: 0.8692652859173148,
        W3: 0.887554218279864,
        W4: 0.8680165930524054,
        mean: 0.8745464545163714
      },
      mae: {
        W1: 1.2570056232427367,
        W2: 1.275265895141264,
        W3: 1.3302605069577849,
        W4: 1.3627653094691468,
        mean: 1.306324333702733
      },
      rmse: {
        W1: 2.7484979283657016,
        W2: 2.8182750776239955,
        W3: 2.8064778214452315,
        W4: 2.7374791096109554,
        mean: 2.777682484261471
      },
      cost_eur: {
        W1: 74998.7544,
        W2: 74913.4609,
        W3: 78819.9398,
        W4: 82234.6243,
        mean: 77741.69485
      },
      stockout_eur_mean: 66143.196375,
      overstock_eur_mean: 11598.498475
    },
    {
      model: "naive",
      wape: {
        W1: 1.0914388969379283,
        W2: 1.1124027913067085,
        W3: 0.9323824782149974,
        W4: 0.9985973498865942,
        mean: 1.0337053790865571
      },
      mae: {
        W1: 1.570899718837863,
        W2: 1.6319636414749568,
        W3: 1.3974488122569462,
        W4: 1.5677739774164832,
        mean: 1.5420215374965622
      },
      rmse: {
        W1: 3.4022774774758533,
        W2: 3.5572110767059253,
        W3: 3.2195851922853036,
        W4: 3.0551475929015637,
        mean: 3.3085553348421612
      },
      cost_eur: {
        W1: 69945.7344,
        W2: 70708.0246,
        W3: 80984.2387,
        W4: 75359.5881,
        mean: 74249.39645
      },
      stockout_eur_mean: 56055.844000000005,
      overstock_eur_mean: 18193.552450000003
    }
  ],
  order_policy: {
    model: "lightgbm_quantile pedido + CQR",
    cost_eur: {
      W1: 43391.96310000001,
      W2: 44186.4899,
      W3: 44267.3914,
      W4: 47343.626299999996,
      mean: 44797.367675
    },
    saving_vs_direct_eur_mean: 19851.815875166474,
    saving_vs_direct_pct: 30.706986206193715,
    stockout_eur_mean: 20987.8085,
    overstock_eur_mean: 23809.559175000002
  },
  bootstrap: [
    {
      first: "lightgbm_direct",
      second: "moving_average_28",
      metric: "wape",
      point: -0.022875097773707775,
      ci_low: -0.02710031502400201,
      ci_high: -0.01878572686236842,
      verdict: "mejora real"
    },
    {
      first: "lightgbm_direct",
      second: "moving_average_28",
      metric: "eur",
      point: 2175.879360547784,
      ci_low: 1649.705413895126,
      ci_high: 2782.7897688447647,
      verdict: "mejora real"
    },
    {
      first: "lightgbm_lag28",
      second: "moving_average_28",
      metric: "wape",
      point: -0.0054143549128433666,
      ci_low: -0.010620096688066374,
      ci_high: 0.00020075372803121333,
      verdict: "no concluyente"
    },
    {
      first: "lightgbm_lag28",
      second: "moving_average_28",
      metric: "eur",
      point: 853.2941044166218,
      ci_low: 241.73527931023068,
      ci_high: 1447.4249667676527,
      verdict: "mejora real"
    },
    {
      first: "lightgbm_quantile pedido + CQR",
      second: "lightgbm_direct",
      metric: "eur",
      point: 19851.81587516646,
      ci_low: 18643.92289644807,
      ci_high: 21095.392824019666,
      verdict: "mejora real"
    }
  ],
  order_policy_sweep: {
    levels: [
      0.75,
      0.9,
      0.921052631579,
      0.93023255814,
      0.975
    ],
    rounding_rule: "nearest",
    assumptions: {
      FOODS: {
        stockout_margin: 0.3,
        overstock_rate: 0.1,
        tau: 0.75
      },
      HOUSEHOLD: {
        stockout_margin: 0.35,
        overstock_rate: 0.03,
        tau: 0.921052631579
      },
      HOBBIES: {
        stockout_margin: 0.4,
        overstock_rate: 0.03,
        tau: 0.93023255814
      }
    },
    rows: [
      {
        policy: "mean",
        level: null,
        cat_id: "FOODS",
        backtest_window: "W1",
        shortage_value_eur: 84304.12828366528,
        excess_value_eur: 69019.84598433788,
        n_rows: 40224
      },
      {
        policy: "mean",
        level: null,
        cat_id: "FOODS",
        backtest_window: "W2",
        shortage_value_eur: 85315.13716522585,
        excess_value_eur: 72991.83627203258,
        n_rows: 40236
      },
      {
        policy: "mean",
        level: null,
        cat_id: "FOODS",
        backtest_window: "W3",
        shortage_value_eur: 77082.84000962114,
        excess_value_eur: 80354.88484952226,
        n_rows: 40236
      },
      {
        policy: "mean",
        level: null,
        cat_id: "FOODS",
        backtest_window: "W4",
        shortage_value_eur: 91255.4746314059,
        excess_value_eur: 74123.8205757298,
        n_rows: 40236
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOBBIES",
        backtest_window: "W1",
        shortage_value_eur: 29375.917670603107,
        excess_value_eur: 28115.03475016724,
        n_rows: 15820
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOBBIES",
        backtest_window: "W2",
        shortage_value_eur: 28082.37211856472,
        excess_value_eur: 29336.110919742416,
        n_rows: 15820
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOBBIES",
        backtest_window: "W3",
        shortage_value_eur: 28869.612559565936,
        excess_value_eur: 29570.275024417548,
        n_rows: 15820
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOBBIES",
        backtest_window: "W4",
        shortage_value_eur: 30656.86618359071,
        excess_value_eur: 30537.69167565674,
        n_rows: 15820
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOUSEHOLD",
        backtest_window: "W1",
        shortage_value_eur: 49521.37736561462,
        excess_value_eur: 46881.33175131361,
        n_rows: 29316
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOUSEHOLD",
        backtest_window: "W2",
        shortage_value_eur: 48026.22649694943,
        excess_value_eur: 48780.118090562275,
        n_rows: 29316
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOUSEHOLD",
        backtest_window: "W3",
        shortage_value_eur: 51796.39670351832,
        excess_value_eur: 52516.467207340494,
        n_rows: 29316
      },
      {
        policy: "mean",
        level: null,
        cat_id: "HOUSEHOLD",
        backtest_window: "W4",
        shortage_value_eur: 54148.01948807605,
        excess_value_eur: 52406.5363688986,
        n_rows: 29316
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "FOODS",
        backtest_window: "W1",
        shortage_value_eur: 48456.43,
        excess_value_eur: 131088.74,
        n_rows: 40224
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "FOODS",
        backtest_window: "W2",
        shortage_value_eur: 51220.11,
        excess_value_eur: 137579.24,
        n_rows: 40236
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "FOODS",
        backtest_window: "W3",
        shortage_value_eur: 48649.35,
        excess_value_eur: 135277.64,
        n_rows: 40236
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "FOODS",
        backtest_window: "W4",
        shortage_value_eur: 55984.0,
        excess_value_eur: 137867.88,
        n_rows: 40236
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOBBIES",
        backtest_window: "W1",
        shortage_value_eur: 18900.31,
        excess_value_eur: 46873.62,
        n_rows: 15820
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOBBIES",
        backtest_window: "W2",
        shortage_value_eur: 18815.75,
        excess_value_eur: 44774.06,
        n_rows: 15820
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOBBIES",
        backtest_window: "W3",
        shortage_value_eur: 18815.6,
        excess_value_eur: 46839.82,
        n_rows: 15820
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOBBIES",
        backtest_window: "W4",
        shortage_value_eur: 21125.68,
        excess_value_eur: 48397.36,
        n_rows: 15820
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOUSEHOLD",
        backtest_window: "W1",
        shortage_value_eur: 31192.07,
        excess_value_eur: 80044.08,
        n_rows: 29316
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOUSEHOLD",
        backtest_window: "W2",
        shortage_value_eur: 30922.62,
        excess_value_eur: 77551.64,
        n_rows: 29316
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOUSEHOLD",
        backtest_window: "W3",
        shortage_value_eur: 35369.32,
        excess_value_eur: 81077.05,
        n_rows: 29316
      },
      {
        policy: "q0.75",
        level: 0.75,
        cat_id: "HOUSEHOLD",
        backtest_window: "W4",
        shortage_value_eur: 35026.74,
        excess_value_eur: 86476.7,
        n_rows: 29316
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "FOODS",
        backtest_window: "W1",
        shortage_value_eur: 20540.61,
        excess_value_eur: 266822.35,
        n_rows: 40224
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "FOODS",
        backtest_window: "W2",
        shortage_value_eur: 20491.18,
        excess_value_eur: 286254.04,
        n_rows: 40236
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "FOODS",
        backtest_window: "W3",
        shortage_value_eur: 17740.420000000002,
        excess_value_eur: 295419.96,
        n_rows: 40236
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "FOODS",
        backtest_window: "W4",
        shortage_value_eur: 26757.58,
        excess_value_eur: 276903.77,
        n_rows: 40236
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOBBIES",
        backtest_window: "W1",
        shortage_value_eur: 8175.11,
        excess_value_eur: 104472.73,
        n_rows: 15820
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOBBIES",
        backtest_window: "W2",
        shortage_value_eur: 6582.65,
        excess_value_eur: 110701.33,
        n_rows: 15820
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOBBIES",
        backtest_window: "W3",
        shortage_value_eur: 6808.11,
        excess_value_eur: 109564.93000000001,
        n_rows: 15820
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOBBIES",
        backtest_window: "W4",
        shortage_value_eur: 8502.44,
        excess_value_eur: 110401.62,
        n_rows: 15820
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOUSEHOLD",
        backtest_window: "W1",
        shortage_value_eur: 12312.98,
        excess_value_eur: 176180.24,
        n_rows: 29316
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOUSEHOLD",
        backtest_window: "W2",
        shortage_value_eur: 10822.74,
        excess_value_eur: 185687.65,
        n_rows: 29316
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOUSEHOLD",
        backtest_window: "W3",
        shortage_value_eur: 13474.57,
        excess_value_eur: 188856.55,
        n_rows: 29316
      },
      {
        policy: "q0.9",
        level: 0.9,
        cat_id: "HOUSEHOLD",
        backtest_window: "W4",
        shortage_value_eur: 13788.17,
        excess_value_eur: 189844.29,
        n_rows: 29316
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "FOODS",
        backtest_window: "W1",
        shortage_value_eur: 15708.210000000001,
        excess_value_eur: 313437.84,
        n_rows: 40224
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "FOODS",
        backtest_window: "W2",
        shortage_value_eur: 17060.670000000002,
        excess_value_eur: 323983.59,
        n_rows: 40236
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "FOODS",
        backtest_window: "W3",
        shortage_value_eur: 13524.1,
        excess_value_eur: 339519.1,
        n_rows: 40236
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "FOODS",
        backtest_window: "W4",
        shortage_value_eur: 22209.09,
        excess_value_eur: 319366.74,
        n_rows: 40236
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOBBIES",
        backtest_window: "W1",
        shortage_value_eur: 6652.55,
        excess_value_eur: 119711.07,
        n_rows: 15820
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOBBIES",
        backtest_window: "W2",
        shortage_value_eur: 5113.38,
        excess_value_eur: 124504.77,
        n_rows: 15820
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOBBIES",
        backtest_window: "W3",
        shortage_value_eur: 5703.77,
        excess_value_eur: 123376.11,
        n_rows: 15820
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOBBIES",
        backtest_window: "W4",
        shortage_value_eur: 6782.03,
        excess_value_eur: 125550.97,
        n_rows: 15820
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOUSEHOLD",
        backtest_window: "W1",
        shortage_value_eur: 9528.33,
        excess_value_eur: 205074.73,
        n_rows: 29316
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOUSEHOLD",
        backtest_window: "W2",
        shortage_value_eur: 8840.58,
        excess_value_eur: 206591.86000000002,
        n_rows: 29316
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOUSEHOLD",
        backtest_window: "W3",
        shortage_value_eur: 11008.9,
        excess_value_eur: 212676.58000000002,
        n_rows: 29316
      },
      {
        policy: "q0.921",
        level: 0.921052631579,
        cat_id: "HOUSEHOLD",
        backtest_window: "W4",
        shortage_value_eur: 10893.17,
        excess_value_eur: 215552.7,
        n_rows: 29316
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "FOODS",
        backtest_window: "W1",
        shortage_value_eur: 13756.79,
        excess_value_eur: 338865.61,
        n_rows: 40224
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "FOODS",
        backtest_window: "W2",
        shortage_value_eur: 15070.62,
        excess_value_eur: 347550.45,
        n_rows: 40236
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "FOODS",
        backtest_window: "W3",
        shortage_value_eur: 11723.77,
        excess_value_eur: 365601.52,
        n_rows: 40236
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "FOODS",
        backtest_window: "W4",
        shortage_value_eur: 20516.39,
        excess_value_eur: 337485.17,
        n_rows: 40236
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOBBIES",
        backtest_window: "W1",
        shortage_value_eur: 5866.72,
        excess_value_eur: 130410.49,
        n_rows: 15820
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOBBIES",
        backtest_window: "W2",
        shortage_value_eur: 4429.53,
        excess_value_eur: 133292.07,
        n_rows: 15820
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOBBIES",
        backtest_window: "W3",
        shortage_value_eur: 4870.11,
        excess_value_eur: 132112.2,
        n_rows: 15820
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOBBIES",
        backtest_window: "W4",
        shortage_value_eur: 6242.2,
        excess_value_eur: 132852.26,
        n_rows: 15820
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOUSEHOLD",
        backtest_window: "W1",
        shortage_value_eur: 8204.32,
        excess_value_eur: 223076.58000000002,
        n_rows: 29316
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOUSEHOLD",
        backtest_window: "W2",
        shortage_value_eur: 7823.2,
        excess_value_eur: 222351.69,
        n_rows: 29316
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOUSEHOLD",
        backtest_window: "W3",
        shortage_value_eur: 9590.02,
        excess_value_eur: 229641.76,
        n_rows: 29316
      },
      {
        policy: "q0.93",
        level: 0.93023255814,
        cat_id: "HOUSEHOLD",
        backtest_window: "W4",
        shortage_value_eur: 9622.39,
        excess_value_eur: 228777.14,
        n_rows: 29316
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "FOODS",
        backtest_window: "W1",
        shortage_value_eur: 5369.53,
        excess_value_eur: 552122.25,
        n_rows: 40224
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "FOODS",
        backtest_window: "W2",
        shortage_value_eur: 5738.63,
        excess_value_eur: 559264.4,
        n_rows: 40236
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "FOODS",
        backtest_window: "W3",
        shortage_value_eur: 3769.78,
        excess_value_eur: 578853.79,
        n_rows: 40236
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "FOODS",
        backtest_window: "W4",
        shortage_value_eur: 11022.36,
        excess_value_eur: 521546.01,
        n_rows: 40236
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOBBIES",
        backtest_window: "W1",
        shortage_value_eur: 2781.44,
        excess_value_eur: 193346.82,
        n_rows: 15820
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOBBIES",
        backtest_window: "W2",
        shortage_value_eur: 1618.39,
        excess_value_eur: 214732.77,
        n_rows: 15820
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOBBIES",
        backtest_window: "W3",
        shortage_value_eur: 1755.0,
        excess_value_eur: 207960.23,
        n_rows: 15820
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOBBIES",
        backtest_window: "W4",
        shortage_value_eur: 2463.97,
        excess_value_eur: 201368.35,
        n_rows: 15820
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOUSEHOLD",
        backtest_window: "W1",
        shortage_value_eur: 3006.95,
        excess_value_eur: 356766.7,
        n_rows: 29316
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOUSEHOLD",
        backtest_window: "W2",
        shortage_value_eur: 2458.88,
        excess_value_eur: 362843.1,
        n_rows: 29316
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOUSEHOLD",
        backtest_window: "W3",
        shortage_value_eur: 3756.38,
        excess_value_eur: 356275.62,
        n_rows: 29316
      },
      {
        policy: "q0.975",
        level: 0.975,
        cat_id: "HOUSEHOLD",
        backtest_window: "W4",
        shortage_value_eur: 3468.18,
        excess_value_eur: 366583.47000000003,
        n_rows: 29316
      }
    ]
  }
};
