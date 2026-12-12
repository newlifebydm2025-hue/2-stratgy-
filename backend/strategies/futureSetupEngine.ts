import type {
  Candle,
  DeltaProduct,
  DeltaTicker,
  ExchangeConfig,
  FutureSetup,
  ScanCoinDiagnostic,
  TradeRecord,
} from '../../src/types/index.js';
import { isFuturesContract } from '../analysis/priceChangeDistribution.js';
import {
  calculateADXSeries,
  calculateATR,
  calculateBollingerSeries,
  calculateDonchianAt,
  calculateEMA,
  calculateRSI,
  calculateSMA,
  dropUnclosedCandle,
  highestHighAt,
  lowestLowAt,
  timeframeToIntervalMs,
} from '../analysis/indicators.js';

export const REQUIRED_CLOSED_CANDLES: Record<'1d' | '4h' | '1h' | '15m', number> = {
  '1d': 250,
  '4h': 300,
  '1h': 300,
  '15m': 300,
};

export interface MultiTimeframeCandles {
  '1d'?: Candle[];
  '4h'?: Candle[];
  '1h'?: Candle[];
  '15m'?: Candle[];
}

export interface DoubleVerifyResult {
  passed: boolean;
  reason: string;
  livePrice: number;
  drift: number;
  maxAllowedDrift: number;
}

export interface SetupExpiryResult {
  expired: boolean;
  reason?: string;
  candlesElapsed: number;
}

export interface ClosedCandleTradeExitResult {
  shouldExit: boolean;
  exitReason?: 'SL HIT' | 'TP HIT' | 'CHANDELIER_STOP' | 'EMA50_EXIT' | 'TIME_STOP';
  exitPrice?: number;
  newSl?: number;
  newChandelierStop?: number;
  candlesHeld: number;
  lastCandleTimeEvaluated: number;
  notes?: string;
}

export function roundToTickSize(price: number, tickSize?: string | number): number {
  if (!Number.isFinite(price) || price <= 0) return 0;
  const tick = typeof tickSize === 'string' ? parseFloat(tickSize) : Number(tickSize || 0);
  if (tick > 0 && Number.isFinite(tick)) {
    const decimals = Math.max(0, Math.min(8, (String(tickSize).split('.')[1] || '').length));
    const rounded = Math.round(price / tick) * tick;
    return Number(rounded.toFixed(decimals));
  }
  if (price >= 1000) return Math.round(price * 100) / 100;
  if (price >= 1) return Math.round(price * 10000) / 10000;
  return Math.round(price * 1000000) / 1000000;
}

export function getFundingRatePercent(ticker: DeltaTicker): number {
  const raw =
    typeof ticker.funding_rate === 'string'
      ? parseFloat(ticker.funding_rate)
      : Number(ticker.funding_rate || 0);
  if (!Number.isFinite(raw)) return 0;
  // Delta ticker funding_rate is typically expressed as % (e.g. 0.01 = 0.01%) or decimal depending on endpoint.
  // Normalise conservatively: if |raw| < 0.005 assume decimal ratio (0.0001 -> 0.01%), else already percent.
  return Math.abs(raw) < 0.005 ? raw * 100 : raw;
}

/**
 * Dual-Strategy + ADX Regime Switching Engine:
 * - Strategy A (Trend Following):
 *   - Higher TF (1D, fallback 4H): Close > EMA200 & EMA50 > EMA200 (Long) / Close < EMA200 & EMA50 < EMA200 (Short)
 *   - Entry TF (4H, fallback 1H -> 15m): Closed candle > DonchianUpper(20) (Long) / < DonchianLower(20) (Short)
 *   - ADX(14) >= adxTrendMin (default 25) AND Volume > volumeMultiplier * VolumeSMA(20) (default 1.5x)
 *   - Funding guard against crowded side
 *   - Entry = close of signal candle (limit order)
 *   - Initial SL = Entry - 2.5 * ATR(14) (Long) / Entry + 2.5 * ATR(14) (Short)
 *   - Exit = Chandelier(22, 3*ATR) trailing on closed candles + Close crosses EMA50 (optional fixed TP via config)
 *
 * - Strategy B (Mean Reversion):
 *   - Entry TF (1H, fallback 15m), trend check on 4H
 *   - ADX(14) <= adxMeanRevMax (default 20)
 *   - Previous closed candle closed outside BB (Z <= -2 & RSI < 30 for Long; Z >= +2 & RSI > 70 for Short)
 *   - Current closed candle closes back INSIDE the band (Close > LowerBB for Long; Close < UpperBB for Short)
 *   - Entry = confirmation candle close (limit order)
 *   - SL = Entry - 1.5 * ATR(14) (Long) / Entry + 1.5 * ATR(14) (Short)
 *   - TP = SMA20
 *   - Reward / Risk >= 1 mandatory
 *   - Time Stop = 12 closed candles
 *
 * - Regime Deadzone:
 *   - adxMeanRevMax < ADX < adxTrendMin (default 20..25) => NO TRADE
 */
export class FutureSetupEngine {
  /**
   * Selects closed candles for a target TF with automatic fallback if insufficient closed candles exist.
   */
  public selectTimeframeWithFallback(
    candlesByTf: MultiTimeframeCandles,
    preferredOrder: Array<'1d' | '4h' | '1h' | '15m'>,
    nowMs = Date.now()
  ): {
    tf: '1d' | '4h' | '1h' | '15m';
    candles: Candle[];
    fallbackFrom?: string;
    reason?: string;
  } | null {
    const primary = preferredOrder[0];
    for (let i = 0; i < preferredOrder.length; i++) {
      const tf = preferredOrder[i];
      const raw = candlesByTf[tf];
      if (!raw || raw.length === 0) continue;
      const closed = dropUnclosedCandle(raw, timeframeToIntervalMs(tf), nowMs);
      const minRequired = REQUIRED_CLOSED_CANDLES[tf];
      if (closed.length >= minRequired) {
        return {
          tf,
          candles: closed,
          fallbackFrom: tf !== primary ? primary : undefined,
          reason:
            tf !== primary
              ? `Auto Fallback ${primary.toUpperCase()} -> ${tf.toUpperCase()} (${primary} closed candles < ${minRequired})`
              : undefined,
        };
      }
    }
    return null;
  }

  /**
   * Primary Dual-Strategy multi-timeframe evaluation (backward compatible)
   */
  public evaluateDualStrategy(
    product: DeltaProduct,
    ticker: DeltaTicker,
    candlesByTf: MultiTimeframeCandles,
    config?: Partial<ExchangeConfig>,
    nowMs = Date.now()
  ): FutureSetup | null {
    return this.evaluateDualStrategyWithDiagnostics(product, ticker, candlesByTf, config, nowMs).setup;
  }

  /**
   * Evaluates Strategy A (Trend) + Strategy B (Mean Reversion) with ADX Regime Switch
   * and returns both the winning setup (if any) AND a live ScanCoinDiagnostic explaining
   * which strategy matched or why no setup was found yet.
   */
  public evaluateDualStrategyWithDiagnostics(
    product: DeltaProduct,
    ticker: DeltaTicker,
    candlesByTf: MultiTimeframeCandles,
    config?: Partial<ExchangeConfig>,
    nowMs = Date.now()
  ): { setup: FutureSetup | null; diagnostic: ScanCoinDiagnostic } {
    const symbol = product.symbol;
    const change24h = Number(ticker.price_change_percent_24h ?? 0);
    const livePrice =
      Number(ticker.mark_price) > 0
        ? Number(ticker.mark_price)
        : Number(ticker.close) > 0
        ? Number(ticker.close)
        : 0;
    const turnoverUsd = Number(ticker.turnover ?? (Number(ticker.volume || 0) * livePrice));
    const fundingPct = getFundingRatePercent(ticker);
    const checkedAt = new Date(nowMs).toISOString();

    if (!symbol || !isFuturesContract(product.contract_type, symbol) || livePrice <= 0) {
      return {
        setup: null,
        diagnostic: {
          coin: symbol || 'UNKNOWN',
          productId: product.id,
          livePrice,
          change24h,
          turnoverUsd,
          fundingRatePct: Math.round(fundingPct * 10000) / 10000,
          regime: 'SKIPPED',
          strategyChecked: 'Contract Filter',
          status: 'NO_SETUP_YET',
          reason: !symbol || livePrice <= 0 ? 'Live mark/close price unavailable' : 'Non-futures contract excluded',
          checkedAt,
        },
      };
    }

    const adxTrendMin = config?.adxTrendMin ?? 25;
    const adxMeanRevMax = config?.adxMeanRevMax ?? 20;
    const volumeMult = config?.volumeMultiplier ?? 1.5;
    const maxFundingPct = config?.maxFundingRatePercent ?? 0.05;
    const optionalTpR = config?.strategyAFixedTpR ?? 0;
    const tickSize = product.tick_size;
    const contractValue = parseFloat(product.contract_value || '1') || 1;

    // ------------------------------------------------------------------
    // 1. EVALUATE STRATEGY A: TREND FOLLOWING (1D Higher TF + 4H Entry TF)
    // ------------------------------------------------------------------
    const stratA = this.tryEvaluateStrategyADiag(
      product,
      ticker,
      candlesByTf,
      {
        adxTrendMin,
        volumeMult,
        maxFundingPct,
        optionalTpR,
        livePrice,
        fundingPct,
        tickSize,
        contractValue,
      },
      nowMs
    );

    if (stratA.setup) {
      return {
        setup: stratA.setup,
        diagnostic: {
          coin: symbol,
          productId: product.id,
          livePrice,
          change24h,
          turnoverUsd,
          adx: stratA.adx,
          rsi: stratA.rsi,
          fundingRatePct: Math.round(fundingPct * 10000) / 10000,
          timeframeChecked: stratA.setup.timeframe,
          higherTimeframeUsed: stratA.setup.higherTimeframeUsed,
          regime: 'TREND',
          strategyChecked: 'Strategy A: Trend Following',
          status: 'SETUP_FOUND',
          direction: stratA.setup.direction,
          score: stratA.setup.score,
          reason: stratA.setup.primaryReason || stratA.setup.reason,
          checkedAt,
        },
      };
    }

    // ------------------------------------------------------------------
    // 2. EVALUATE STRATEGY B: MEAN REVERSION (4H Trend Check + 1H Entry)
    // ------------------------------------------------------------------
    const stratB = this.tryEvaluateStrategyBDiag(
      product,
      ticker,
      candlesByTf,
      {
        adxMeanRevMax,
        livePrice,
        fundingPct,
        tickSize,
        contractValue,
      },
      nowMs
    );

    if (stratB.setup) {
      return {
        setup: stratB.setup,
        diagnostic: {
          coin: symbol,
          productId: product.id,
          livePrice,
          change24h,
          turnoverUsd,
          adx: stratB.adx,
          rsi: stratB.rsi,
          zScore: stratB.zScore,
          fundingRatePct: Math.round(fundingPct * 10000) / 10000,
          timeframeChecked: stratB.setup.timeframe,
          higherTimeframeUsed: stratB.setup.higherTimeframeUsed,
          regime: 'MEAN_REVERSION',
          strategyChecked: 'Strategy B: Mean Reversion',
          status: 'SETUP_FOUND',
          direction: stratB.setup.direction,
          score: stratB.setup.score,
          reason: stratB.setup.primaryReason || stratB.setup.reason,
          checkedAt,
        },
      };
    }

    // ------------------------------------------------------------------
    // 3. SYNTHESIZE CLEAR "NO SETUP YET" DIAGNOSTIC REASON
    // ------------------------------------------------------------------
    const aMissing = stratA.missingConditions || [];
    const bMissing = stratB.missingConditions || [];
    const aAdx = stratA.adx;
    const bAdx = stratB.adx;

    // Both lacked enough closed candles
    if (stratA.insufficientCandles && stratB.insufficientCandles) {
      const counts = (['1d', '4h', '1h', '15m'] as const)
        .map((tf) => `${tf.toUpperCase()}: ${candlesByTf[tf]?.length || 0}/${REQUIRED_CLOSED_CANDLES[tf]}`)
        .join(', ');
      return {
        setup: null,
        diagnostic: {
          coin: symbol,
          productId: product.id,
          livePrice,
          change24h,
          turnoverUsd,
          fundingRatePct: Math.round(fundingPct * 10000) / 10000,
          regime: 'INSUFFICIENT_DATA',
          strategyChecked: 'Candle History Check',
          status: 'NO_SETUP_YET',
          reason: `Abhi setup nahi mila: Sufficient closed candles available nahi hain (${counts})`,
          missingConditions: [`Closed candles < required (${counts})`],
          checkedAt,
        },
      };
    }

    // If ADX falls strictly inside deadzone (adxMeanRevMax < ADX < adxTrendMin) on active entry timeframes
    const primaryAdx = aAdx ?? bAdx;
    const aInDeadzone = aAdx !== undefined && aAdx > adxMeanRevMax && aAdx < adxTrendMin;
    const bInDeadzone = bAdx !== undefined && bAdx > adxMeanRevMax && bAdx < adxTrendMin;

    if ((aInDeadzone && (bAdx === undefined || bInDeadzone)) || (bInDeadzone && aAdx === undefined)) {
      const dzAdx = (aAdx ?? bAdx ?? 0).toFixed(1);
      return {
        setup: null,
        diagnostic: {
          coin: symbol,
          productId: product.id,
          livePrice,
          change24h,
          turnoverUsd,
          adx: aAdx ?? bAdx,
          rsi: stratB.rsi ?? stratA.rsi,
          zScore: stratB.zScore,
          fundingRatePct: Math.round(fundingPct * 10000) / 10000,
          timeframeChecked: stratA.tfUsed || stratB.tfUsed,
          higherTimeframeUsed: stratA.htfUsed || stratB.htfUsed,
          regime: 'DEADZONE',
          strategyChecked: `ADX Deadzone (${adxMeanRevMax}-${adxTrendMin})`,
          status: 'NO_SETUP_YET',
          reason: `Abhi setup nahi mila: ADX=${dzAdx} deadzone (${adxMeanRevMax}-${adxTrendMin}) me hai — Trend A (>=${adxTrendMin}) aur Mean Rev B (<=${adxMeanRevMax}) dono inactive hain`,
          missingConditions: [`ADX=${dzAdx} deadzone me hai (chahiye >=${adxTrendMin} ya <=${adxMeanRevMax})`],
          checkedAt,
        },
      };
    }

    // Strategy A Trend regime active (ADX >= adxTrendMin)
    if (aAdx !== undefined && aAdx >= adxTrendMin) {
      return {
        setup: null,
        diagnostic: {
          coin: symbol,
          productId: product.id,
          livePrice,
          change24h,
          turnoverUsd,
          adx: aAdx,
          rsi: stratA.rsi,
          fundingRatePct: Math.round(fundingPct * 10000) / 10000,
          timeframeChecked: stratA.tfUsed,
          higherTimeframeUsed: stratA.htfUsed,
          regime: 'TREND',
          strategyChecked: 'Strategy A: Trend Following',
          status: 'NO_SETUP_YET',
          reason: `Abhi setup nahi mila (Strategy A Trend, ADX=${aAdx.toFixed(1)}): ${aMissing.join(' • ')}`,
          missingConditions: aMissing,
          checkedAt,
        },
      };
    }

    // Strategy B Mean Reversion regime active (ADX <= adxMeanRevMax)
    if (bAdx !== undefined && bAdx <= adxMeanRevMax) {
      return {
        setup: null,
        diagnostic: {
          coin: symbol,
          productId: product.id,
          livePrice,
          change24h,
          turnoverUsd,
          adx: bAdx,
          rsi: stratB.rsi,
          zScore: stratB.zScore,
          fundingRatePct: Math.round(fundingPct * 10000) / 10000,
          timeframeChecked: stratB.tfUsed,
          higherTimeframeUsed: stratB.htfUsed,
          regime: 'MEAN_REVERSION',
          strategyChecked: 'Strategy B: Mean Reversion',
          status: 'NO_SETUP_YET',
          reason: `Abhi setup nahi mila (Strategy B Mean Reversion, ADX=${bAdx.toFixed(1)}): ${bMissing.join(' • ')}`,
          missingConditions: bMissing,
          checkedAt,
        },
      };
    }

    // Mixed TF ADX (e.g., 4H ADX <= 20 while 1H ADX >= 25): summarize both checks cleanly
    const combinedMissing = [...aMissing, ...bMissing].filter(Boolean);
    return {
      setup: null,
      diagnostic: {
        coin: symbol,
        productId: product.id,
        livePrice,
        change24h,
        turnoverUsd,
        adx: primaryAdx,
        rsi: stratB.rsi ?? stratA.rsi,
        zScore: stratB.zScore,
        fundingRatePct: Math.round(fundingPct * 10000) / 10000,
        timeframeChecked: stratA.tfUsed || stratB.tfUsed,
        higherTimeframeUsed: stratA.htfUsed || stratB.htfUsed,
        regime: aAdx !== undefined && aAdx >= adxTrendMin ? 'TREND' : bAdx !== undefined && bAdx <= adxMeanRevMax ? 'MEAN_REVERSION' : 'DEADZONE',
        strategyChecked: 'Dual Strategy A & B',
        status: 'NO_SETUP_YET',
        reason: `Abhi setup nahi mila: ${combinedMissing.slice(0, 3).join(' • ') || 'Conditions pending'}`,
        missingConditions: combinedMissing,
        checkedAt,
      },
    };
  }

  private tryEvaluateStrategyADiag(
    product: DeltaProduct,
    ticker: DeltaTicker,
    candlesByTf: MultiTimeframeCandles,
    params: {
      adxTrendMin: number;
      volumeMult: number;
      maxFundingPct: number;
      optionalTpR: number;
      livePrice: number;
      fundingPct: number;
      tickSize?: string;
      contractValue: number;
    },
    nowMs: number
  ): {
    setup: FutureSetup | null;
    insufficientCandles?: boolean;
    tfUsed?: string;
    htfUsed?: string;
    adx?: number;
    rsi?: number;
    missingConditions: string[];
  } {
    const missingConditions: string[] = [];

    // Entry TF: 4H -> 1H -> 15m
    const entrySelection = this.selectTimeframeWithFallback(candlesByTf, ['4h', '1h', '15m'], nowMs);
    if (!entrySelection) {
      return {
        setup: null,
        insufficientCandles: true,
        missingConditions: ['4H/1H/15m closed candles < 300'],
      };
    }

    // Higher TF: 1D -> 4H
    const htfSelection = this.selectTimeframeWithFallback(candlesByTf, ['1d', '4h'], nowMs);
    if (!htfSelection) {
      return {
        setup: null,
        insufficientCandles: true,
        tfUsed: entrySelection.tf,
        missingConditions: ['1D/4H higher-timeframe closed candles insufficient'],
      };
    }

    const entryCandles = entrySelection.candles;
    const idx = entryCandles.length - 1;
    const signalCandle = entryCandles[idx];
    const closes = entryCandles.map((c) => c.close);
    const volumes = entryCandles.map((c) => c.volume || 0);

    const adxData = calculateADXSeries(entryCandles, 14);
    const currentAdx = Math.round(adxData.adx[idx] * 100) / 100;
    const rsiArr = calculateRSI(closes, 14);
    const currentRsi = Math.round(rsiArr[idx] * 10) / 10;

    if (currentAdx < params.adxTrendMin) {
      missingConditions.push(`${entrySelection.tf.toUpperCase()} ADX=${currentAdx.toFixed(1)} < ${params.adxTrendMin}`);
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: htfSelection.tf,
        adx: currentAdx,
        rsi: currentRsi,
        missingConditions,
      };
    }

    const htfCandles = htfSelection.candles;
    const htfCloses = htfCandles.map((c) => c.close);
    const htfEma50 = calculateEMA(htfCloses, 50);
    const htfEma200 = calculateEMA(htfCloses, 200);
    const htfIdx = htfCandles.length - 1;
    const htfClose = htfCandles[htfIdx].close;
    const htf50 = htfEma50[htfIdx];
    const htf200 = htfEma200[htfIdx];

    const htfBullish = htfClose > htf200 && htf50 > htf200;
    const htfBearish = htfClose < htf200 && htf50 < htf200;
    if (!htfBullish && !htfBearish) {
      missingConditions.push(`${htfSelection.tf.toUpperCase()} EMA50/EMA200 aligned nahi hai`);
    }

    const atrArr = calculateATR(entryCandles, 14);
    const currentAtr = atrArr[idx];
    if (!Number.isFinite(currentAtr) || currentAtr <= 0) {
      missingConditions.push('ATR(14) valid nahi hai');
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: htfSelection.tf,
        adx: currentAdx,
        rsi: currentRsi,
        missingConditions,
      };
    }

    const volSma20 = calculateSMA(volumes, 20)[idx];
    const rvol = Number.isFinite(volSma20) && volSma20 > 0 ? signalCandle.volume / volSma20 : 0;
    if (!Number.isFinite(volSma20) || volSma20 <= 0 || signalCandle.volume <= params.volumeMult * volSma20) {
      missingConditions.push(`Volume ${rvol.toFixed(2)}x <= ${params.volumeMult}x SMA20`);
    }

    // Donchian(20) strictly excluding current candle `idx`
    const donchian = calculateDonchianAt(entryCandles, idx, 20);
    const entryEma50 = calculateEMA(closes, 50)[idx];

    let direction: 'BUY/LONG' | 'SELL/SHORT' | null = null;
    if (htfBullish) {
      if (signalCandle.close > donchian.upper) {
        if (params.fundingPct > params.maxFundingPct) {
          missingConditions.push(`Long funding crowded (${params.fundingPct.toFixed(4)}% > ${params.maxFundingPct}%)`);
        } else {
          direction = 'BUY/LONG';
        }
      } else {
        missingConditions.push(
          `${entrySelection.tf.toUpperCase()} Close ($${signalCandle.close}) Donchian Upper ($${donchian.upper.toFixed(4)}) ke upar band nahi hua`
        );
      }
    } else if (htfBearish) {
      if (signalCandle.close < donchian.lower) {
        if (params.fundingPct < -params.maxFundingPct) {
          missingConditions.push(`Short funding crowded (${params.fundingPct.toFixed(4)}% < -${params.maxFundingPct}%)`);
        } else {
          direction = 'SELL/SHORT';
        }
      } else {
        missingConditions.push(
          `${entrySelection.tf.toUpperCase()} Close ($${signalCandle.close}) Donchian Lower ($${donchian.lower.toFixed(4)}) ke niche band nahi hua`
        );
      }
    }

    if (!direction || missingConditions.length > 0) {
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: htfSelection.tf,
        adx: currentAdx,
        rsi: currentRsi,
        missingConditions,
      };
    }

    const isLong = direction === 'BUY/LONG';
    const entryPrice = roundToTickSize(signalCandle.close, params.tickSize);
    const rawSl = isLong ? entryPrice - 2.5 * currentAtr : entryPrice + 2.5 * currentAtr;
    const sl = roundToTickSize(rawSl, params.tickSize);
    if (sl <= 0 || Math.abs(entryPrice - sl) <= 0) {
      missingConditions.push('Invalid SL distance');
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: htfSelection.tf,
        adx: currentAdx,
        rsi: currentRsi,
        missingConditions,
      };
    }

    // No fixed TP by default (0 = Chandelier + EMA50 trailing exit), optional R-multiple TP if user sets strategyAFixedTpR > 0
    const riskDist = Math.abs(entryPrice - sl);
    const tp1 =
      params.optionalTpR > 0
        ? roundToTickSize(
            isLong ? entryPrice + params.optionalTpR * riskDist : entryPrice - params.optionalTpR * riskDist,
            params.tickSize
          )
        : 0;

    const hh22 = highestHighAt(entryCandles, idx, 22);
    const ll22 = lowestLowAt(entryCandles, idx, 22);
    const chandelierStop = roundToTickSize(
      isLong ? Math.max(sl, hh22 - 3 * currentAtr) : Math.min(sl, ll22 + 3 * currentAtr),
      params.tickSize
    );

    const riskPercent = entryPrice > 0 ? Math.round((riskDist / entryPrice) * 10000) / 100 : 0;
    const rewardPercent =
      tp1 > 0 && entryPrice > 0
        ? Math.round((Math.abs(tp1 - entryPrice) / entryPrice) * 10000) / 100
        : Math.round(((3 * currentAtr) / entryPrice) * 10000) / 100;
    const riskReward = params.optionalTpR > 0 ? params.optionalTpR : 0;

    const dist = Math.abs(params.livePrice - entryPrice);
    const distPct = entryPrice > 0 ? (dist / entryPrice) * 100 : 0;
    const rvolRounded = Math.round(rvol * 100) / 100;
    const intervalMs = timeframeToIntervalMs(entrySelection.tf);

    const fallbackNote = [
      entrySelection.reason,
      htfSelection.reason ? `HTF: ${htfSelection.reason}` : undefined,
    ]
      .filter(Boolean)
      .join(' | ');

    const primaryReason = `[Strategy A: Trend] ${direction} ${entrySelection.tf.toUpperCase()} Donchian(20) breakout | ${htfSelection.tf.toUpperCase()} EMA50/200 aligned | ADX=${currentAdx.toFixed(1)}, Vol=${rvolRounded}x`;

    const setup: FutureSetup = {
      id: `ST_A_${product.symbol}_${entrySelection.tf}_${signalCandle.time}`,
      coin: product.symbol,
      exchange: 'Delta',
      instrumentType: 'Future',
      direction,
      currentPrice: params.livePrice,
      triggerPrice: entryPrice,
      entryPrice,
      tp1,
      sl,
      distanceToTrigger: roundToTickSize(dist, params.tickSize),
      distanceToTriggerPercent: Math.round(distPct * 1000) / 1000,
      expectedMovePercent: rewardPercent,
      riskPercent,
      rewardPercent,
      riskReward,
      score: Math.min(99, Math.round(70 + Math.min(20, currentAdx - params.adxTrendMin) + Math.min(9, rvolRounded * 3))),
      historicalProbability: 0,
      sampleSize: entryCandles.length,
      confidence: Math.min(95, Math.round(65 + (currentAdx - params.adxTrendMin))),
      reason: primaryReason,
      whyFormed: `${primaryReason}${fallbackNote ? ` [${fallbackNote}]` : ''}`,
      primaryReason,
      supportingReasons: [
        `HTF (${htfSelection.tf.toUpperCase()}) Trend: Close $${htfClose.toFixed(2)} ${isLong ? '>' : '<'} EMA200 ($${htf200.toFixed(2)}), EMA50 ($${htf50.toFixed(2)})`,
        `Entry (${entrySelection.tf.toUpperCase()}): Close $${signalCandle.close} broke Donchian(20) ${isLong ? 'Upper' : 'Lower'} ($${(isLong ? donchian.upper : donchian.lower).toFixed(4)})`,
        `Regime ADX(14): ${currentAdx.toFixed(2)} >= ${params.adxTrendMin}`,
        `Volume Surge: ${rvolRounded}x VolumeSMA(20) (> ${params.volumeMult}x)`,
        `Funding Rate: ${params.fundingPct.toFixed(4)}% (within ±${params.maxFundingPct}%)`,
        `Exit Rule: Chandelier(22, 3xATR) initial $${chandelierStop} + Close ${isLong ? '<' : '>'} EMA50 ($${entryEma50.toFixed(4)})${tp1 > 0 ? ` | Optional TP $${tp1}` : ' | Trailing Only'}`,
        ...(fallbackNote ? [`Timeframe Fallback: ${fallbackNote}`] : []),
      ],
      historicalEvidence: `Closed-candle Strategy A evaluated on ${entryCandles.length} (${entrySelection.tf}) + ${htfCandles.length} (${htfSelection.tf}) bars`,
      indicatorConfirmations: {
        trend: isLong ? 'HTF UPTREND (EMA50 > EMA200)' : 'HTF DOWNTREND (EMA50 < EMA200)',
        rsi: currentRsi,
        macd: 'N/A (Donchian+ADX System)',
        adx: Math.round(currentAdx * 10) / 10,
        volumeProfile: `${rvolRounded}x VolumeSMA(20)`,
        volatility: `ATR(14): ${currentAtr.toFixed(4)}`,
        pattern: 'Donchian(20) Breakout',
        marketStructure: fallbackNote || `${htfSelection.tf.toUpperCase()} -> ${entrySelection.tf.toUpperCase()}`,
      },
      status: 'WATCHING',
      createdAt: new Date(nowMs).toISOString(),
      productId: product.id,
      timeframe: entrySelection.tf,
      source: 'DualStrategyEngine',
      strategy: 'Strategy A: Trend Following',
      strategyType: 'TREND_A',
      regime: 'TREND',
      adxAtSignal: currentAdx,
      atrAtSignal: currentAtr,
      ema50AtSignal: entryEma50,
      ema200AtSignal: htf200,
      chandelierStop,
      candleIntervalMs: intervalMs,
      signalCandleTime: signalCandle.time,
      fallbackFromTimeframe: entrySelection.fallbackFrom,
      higherTimeframeUsed: htfSelection.tf,
      contractValue: params.contractValue,
      tickSize: params.tickSize,
      fundingRateAtSignal: params.fundingPct,
      invalidationCondition: `Expires after 2 closed ${entrySelection.tf} candles, SL touched, drift > 1xATR, or ADX < ${params.adxTrendMin}`,
    };

    return {
      setup,
      tfUsed: entrySelection.tf,
      htfUsed: htfSelection.tf,
      adx: currentAdx,
      rsi: currentRsi,
      missingConditions: [],
    };
  }

  private tryEvaluateStrategyBDiag(
    product: DeltaProduct,
    ticker: DeltaTicker,
    candlesByTf: MultiTimeframeCandles,
    params: {
      adxMeanRevMax: number;
      livePrice: number;
      fundingPct: number;
      tickSize?: string;
      contractValue: number;
    },
    nowMs: number
  ): {
    setup: FutureSetup | null;
    insufficientCandles?: boolean;
    tfUsed?: string;
    htfUsed?: string;
    adx?: number;
    rsi?: number;
    zScore?: number;
    missingConditions: string[];
  } {
    const missingConditions: string[] = [];

    // Entry TF: 1H -> 15m
    const entrySelection = this.selectTimeframeWithFallback(candlesByTf, ['1h', '15m'], nowMs);
    if (!entrySelection) {
      return {
        setup: null,
        insufficientCandles: true,
        missingConditions: ['1H/15m closed candles < 300'],
      };
    }

    // 4H trend context check (fallback 1H if 4H unavailable)
    const contextSelection = this.selectTimeframeWithFallback(candlesByTf, ['4h', '1h'], nowMs);

    const entryCandles = entrySelection.candles;
    if (entryCandles.length < 25) {
      return {
        setup: null,
        insufficientCandles: true,
        tfUsed: entrySelection.tf,
        htfUsed: contextSelection?.tf || '4h',
        missingConditions: ['Entry closed candles < 25'],
      };
    }

    const idx = entryCandles.length - 1;
    const prevIdx = idx - 1;
    const prevCandle = entryCandles[prevIdx];
    const currCandle = entryCandles[idx];

    const closes = entryCandles.map((c) => c.close);
    const adxData = calculateADXSeries(entryCandles, 14);
    const currentAdx = Math.round(adxData.adx[idx] * 100) / 100;
    const bb = calculateBollingerSeries(closes, 20, 2);
    const rsiArr = calculateRSI(closes, 14);
    const atrArr = calculateATR(entryCandles, 14);

    const prevBb = bb[prevIdx];
    const currBb = bb[idx];
    const prevRsi = rsiArr[prevIdx];
    const currRsi = rsiArr[idx];
    const currentAtr = atrArr[idx];
    const roundedCurrZ = Math.round(currBb.zScore * 100) / 100;
    const roundedPrevZ = Math.round(prevBb.zScore * 100) / 100;
    const roundedPrevRsi = Math.round(prevRsi * 10) / 10;
    const roundedCurrRsi = Math.round(currRsi * 10) / 10;

    // Regime check: Strategy B requires ADX <= adxMeanRevMax
    if (currentAdx > params.adxMeanRevMax || currentAdx <= 0) {
      missingConditions.push(`${entrySelection.tf.toUpperCase()} ADX=${currentAdx.toFixed(1)} > ${params.adxMeanRevMax}`);
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: contextSelection?.tf || '4h',
        adx: currentAdx,
        rsi: roundedCurrRsi,
        zScore: roundedCurrZ,
        missingConditions,
      };
    }

    if (!Number.isFinite(currentAtr) || currentAtr <= 0) {
      missingConditions.push('ATR(14) valid nahi hai');
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: contextSelection?.tf || '4h',
        adx: currentAdx,
        rsi: roundedCurrRsi,
        zScore: roundedCurrZ,
        missingConditions,
      };
    }

    // 4H context label
    let htfTrendNote = '4H Range / Low ADX';
    let ema50AtSignal = currBb.middle;
    if (contextSelection && contextSelection.candles.length >= 50) {
      const cCloses = contextSelection.candles.map((c) => c.close);
      const cEma50 = calculateEMA(cCloses, 50);
      const cLast = contextSelection.candles[contextSelection.candles.length - 1].close;
      const cE50 = cEma50[cEma50.length - 1];
      ema50AtSignal = cE50;
      htfTrendNote = `${contextSelection.tf.toUpperCase()} Close ${cLast >= cE50 ? '>=' : '<'} EMA50`;
    }

    // Long: previous closed candle closed below Lower BB (Z <= -2) and RSI(14) < 30; current closes back INSIDE Lower BB
    const longTriggered =
      prevCandle.close < prevBb.lower &&
      prevBb.zScore <= -2 &&
      prevRsi < 30 &&
      currCandle.close > currBb.lower;

    // Short: previous closed candle closed above Upper BB (Z >= +2) and RSI(14) > 70; current closes back INSIDE Upper BB
    const shortTriggered =
      prevCandle.close > prevBb.upper &&
      prevBb.zScore >= 2 &&
      prevRsi > 70 &&
      currCandle.close < currBb.upper;

    if (!longTriggered && !shortTriggered) {
      if (prevBb.zScore <= -2 && prevRsi < 30 && currCandle.close <= currBb.lower) {
        missingConditions.push(
          `Prev candle oversold tha (Z=${roundedPrevZ}, RSI=${roundedPrevRsi}), lekin current candle Lower BB ($${currBb.lower.toFixed(4)}) ke andar close nahi hua`
        );
      } else if (prevBb.zScore >= 2 && prevRsi > 70 && currCandle.close >= currBb.upper) {
        missingConditions.push(
          `Prev candle overbought tha (Z=${roundedPrevZ}, RSI=${roundedPrevRsi}), lekin current candle Upper BB ($${currBb.upper.toFixed(4)}) ke andar close nahi hua`
        );
      } else {
        missingConditions.push(
          `${entrySelection.tf.toUpperCase()} BB extreme trigger nahi hua (Prev Z=${roundedPrevZ}, RSI=${roundedPrevRsi}; chahiye Z<=-2 & RSI<30 ya Z>=+2 & RSI>70)`
        );
      }
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: contextSelection?.tf || '4h',
        adx: currentAdx,
        rsi: roundedCurrRsi,
        zScore: roundedCurrZ,
        missingConditions,
      };
    }

    const direction: 'BUY/LONG' | 'SELL/SHORT' = longTriggered ? 'BUY/LONG' : 'SELL/SHORT';
    const isLong = direction === 'BUY/LONG';

    const entryPrice = roundToTickSize(currCandle.close, params.tickSize);
    const sl = roundToTickSize(
      isLong ? entryPrice - 1.5 * currentAtr : entryPrice + 1.5 * currentAtr,
      params.tickSize
    );
    const tp1 = roundToTickSize(currBb.middle, params.tickSize); // SMA20

    // Sanity & Reward/Risk >= 1 check
    if ((isLong && (tp1 <= entryPrice || sl >= entryPrice)) || (!isLong && (tp1 >= entryPrice || sl <= entryPrice))) {
      missingConditions.push(`Entry ($${entryPrice}) vs SMA20 TP ($${tp1}) geometry valid nahi hai`);
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: contextSelection?.tf || '4h',
        adx: currentAdx,
        rsi: roundedCurrRsi,
        zScore: roundedCurrZ,
        missingConditions,
      };
    }

    const riskDist = Math.abs(entryPrice - sl);
    const rewardDist = Math.abs(tp1 - entryPrice);
    if (riskDist <= 0) {
      missingConditions.push('Risk distance 0 hai');
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: contextSelection?.tf || '4h',
        adx: currentAdx,
        rsi: roundedCurrRsi,
        zScore: roundedCurrZ,
        missingConditions,
      };
    }

    const riskReward = Math.round((rewardDist / riskDist) * 100) / 100;
    if (riskReward < 1.0) {
      missingConditions.push(`Reward/Risk (${riskReward}:1) < 1.0 minimum requirement`);
      return {
        setup: null,
        tfUsed: entrySelection.tf,
        htfUsed: contextSelection?.tf || '4h',
        adx: currentAdx,
        rsi: roundedCurrRsi,
        zScore: roundedCurrZ,
        missingConditions,
      };
    }

    const riskPercent = Math.round((riskDist / entryPrice) * 10000) / 100;
    const rewardPercent = Math.round((rewardDist / entryPrice) * 10000) / 100;
    const dist = Math.abs(params.livePrice - entryPrice);
    const distPct = entryPrice > 0 ? (dist / entryPrice) * 100 : 0;
    const intervalMs = timeframeToIntervalMs(entrySelection.tf);

    const primaryReason = `[Strategy B: Mean Reversion] ${direction} ${entrySelection.tf.toUpperCase()} BB Snapback | Prev Z=${prevBb.zScore.toFixed(2)}, Prev RSI=${prevRsi.toFixed(1)}, ADX=${currentAdx.toFixed(1)} | R:R=${riskReward}:1`;

    const setup: FutureSetup = {
      id: `ST_B_${product.symbol}_${entrySelection.tf}_${currCandle.time}`,
      coin: product.symbol,
      exchange: 'Delta',
      instrumentType: 'Future',
      direction,
      currentPrice: params.livePrice,
      triggerPrice: entryPrice,
      entryPrice,
      tp1,
      sl,
      distanceToTrigger: roundToTickSize(dist, params.tickSize),
      distanceToTriggerPercent: Math.round(distPct * 1000) / 1000,
      expectedMovePercent: rewardPercent,
      riskPercent,
      rewardPercent,
      riskReward,
      score: Math.min(99, Math.round(70 + Math.min(15, Math.abs(prevBb.zScore) * 4) + Math.min(10, riskReward * 4))),
      historicalProbability: 0,
      sampleSize: entryCandles.length,
      confidence: Math.min(92, Math.round(65 + Math.abs(prevBb.zScore) * 5)),
      reason: primaryReason,
      whyFormed: `${primaryReason}${entrySelection.reason ? ` [${entrySelection.reason}]` : ''}`,
      primaryReason,
      supportingReasons: [
        `Regime ADX(14): ${currentAdx.toFixed(2)} <= ${params.adxMeanRevMax} (Mean Reversion Regime)`,
        `Prev Closed Candle: Z-Score=${prevBb.zScore.toFixed(2)}, RSI(14)=${prevRsi.toFixed(1)} outside BB(20, 2)`,
        `Confirmation Candle: Closed back inside BB at $${currCandle.close} (curr RSI ${currRsi.toFixed(1)})`,
        `Target SMA(20): $${tp1} | SL (1.5x ATR): $${sl} | R:R = ${riskReward}:1 (>= 1.0)`,
        `Context: ${htfTrendNote} | Time Stop: 12 closed ${entrySelection.tf} candles`,
        ...(entrySelection.reason ? [`Timeframe Fallback: ${entrySelection.reason}`] : []),
      ],
      historicalEvidence: `Closed-candle Strategy B evaluated on ${entryCandles.length} (${entrySelection.tf}) bars`,
      indicatorConfirmations: {
        trend: htfTrendNote,
        rsi: roundedCurrRsi,
        macd: `BB Z=${prevBb.zScore.toFixed(2)}`,
        adx: Math.round(currentAdx * 10) / 10,
        volumeProfile: 'Mean Reversion Snapback',
        volatility: `ATR(14): ${currentAtr.toFixed(4)}`,
        pattern: 'BB(20,2) Extreme Re-Entry',
        marketStructure: entrySelection.reason || entrySelection.tf.toUpperCase(),
      },
      status: 'WATCHING',
      createdAt: new Date(nowMs).toISOString(),
      productId: product.id,
      timeframe: entrySelection.tf,
      source: 'DualStrategyEngine',
      strategy: 'Strategy B: Mean Reversion',
      strategyType: 'MEAN_REV_B',
      regime: 'MEAN_REVERSION',
      adxAtSignal: currentAdx,
      atrAtSignal: currentAtr,
      ema50AtSignal,
      candleIntervalMs: intervalMs,
      signalCandleTime: currCandle.time,
      fallbackFromTimeframe: entrySelection.fallbackFrom,
      higherTimeframeUsed: contextSelection?.tf || '4h',
      contractValue: params.contractValue,
      tickSize: params.tickSize,
      fundingRateAtSignal: params.fundingPct,
      invalidationCondition: `Expires after 3 closed ${entrySelection.tf} candles, TP/SL touched, drift > 1xATR, or ADX > ${params.adxMeanRevMax}`,
    };

    return {
      setup,
      tfUsed: entrySelection.tf,
      htfUsed: contextSelection?.tf || '4h',
      adx: currentAdx,
      rsi: roundedCurrRsi,
      zScore: roundedCurrZ,
      missingConditions: [],
    };
  }

  /**
   * Backwards-compatible wrapper for single-TF calls (e.g. BacktestEngine when single TF candles provided)
   */
  public evaluateInstrument(
    product: DeltaProduct,
    ticker: DeltaTicker,
    candles: Candle[],
    _historicalForensics: any[] = [],
    _minRiskReward?: number,
    config?: Partial<ExchangeConfig>,
    tf: '1d' | '4h' | '1h' | '15m' = '1h'
  ): FutureSetup | null {
    const candlesByTf: MultiTimeframeCandles = {
      '1d': candles,
      '4h': candles,
      '1h': candles,
      '15m': candles,
      [tf]: candles,
    };
    const lastTime = candles.length > 0 ? candles[candles.length - 1].time : Date.now();
    // Add intervalMs so the last passed candle in a closed backtest slice is treated as closed
    return this.evaluateDualStrategy(
      product,
      ticker,
      candlesByTf,
      config,
      lastTime + timeframeToIntervalMs(tf) + 2000
    );
  }

  /**
   * Second Verification Pass (after 30-60s delay):
   * Verifies ADX regime still holds, signal conditions haven't collapsed, and live price drift <= 0.3 * ATR(14).
   */
  public verifyPendingSetup(
    setup: FutureSetup,
    livePrice: number,
    closedEntryCandles: Candle[],
    config?: Partial<ExchangeConfig>
  ): DoubleVerifyResult {
    const atr = setup.atrAtSignal && setup.atrAtSignal > 0 ? setup.atrAtSignal : setup.entryPrice * 0.01;
    const maxAllowedDrift = 0.3 * atr;
    const drift = Math.abs(livePrice - setup.entryPrice);

    if (drift > maxAllowedDrift) {
      return {
        passed: false,
        reason: `Double Verify Failed: Live price drift ($${drift.toFixed(4)}) exceeded 0.3xATR ($${maxAllowedDrift.toFixed(4)}).`,
        livePrice,
        drift,
        maxAllowedDrift,
      };
    }

    const adxTrendMin = config?.adxTrendMin ?? 25;
    const adxMeanRevMax = config?.adxMeanRevMax ?? 20;

    if (closedEntryCandles.length >= 30) {
      const adxSeries = calculateADXSeries(closedEntryCandles, 14).adx;
      const latestAdx = adxSeries[adxSeries.length - 1];
      if (setup.strategyType === 'TREND_A' && latestAdx < adxTrendMin) {
        return {
          passed: false,
          reason: `Double Verify Failed: ADX dropped to ${latestAdx.toFixed(2)} (< ${adxTrendMin}) before execution.`,
          livePrice,
          drift,
          maxAllowedDrift,
        };
      }
      if (setup.strategyType === 'MEAN_REV_B' && latestAdx > adxMeanRevMax) {
        return {
          passed: false,
          reason: `Double Verify Failed: ADX rose to ${latestAdx.toFixed(2)} (> ${adxMeanRevMax}) before execution.`,
          livePrice,
          drift,
          maxAllowedDrift,
        };
      }
    }

    // Ensure SL/TP were not already breached during wait window
    const isLong = setup.direction === 'BUY/LONG';
    if (isLong && livePrice <= setup.sl) {
      return {
        passed: false,
        reason: `Double Verify Failed: SL ($${setup.sl}) already breached at $${livePrice}.`,
        livePrice,
        drift,
        maxAllowedDrift,
      };
    }
    if (!isLong && livePrice >= setup.sl) {
      return {
        passed: false,
        reason: `Double Verify Failed: SL ($${setup.sl}) already breached at $${livePrice}.`,
        livePrice,
        drift,
        maxAllowedDrift,
      };
    }

    return {
      passed: true,
      reason: `Double Verify Passed: Drift $${drift.toFixed(4)} <= 0.3xATR ($${maxAllowedDrift.toFixed(4)}), regime confirmed.`,
      livePrice,
      drift,
      maxAllowedDrift,
    };
  }

  /**
   * Setup Expiry Rules:
   * - Strategy A expires after 2 closed entry candles
   * - Strategy B expires after 3 closed entry candles
   * - Expires if SL or TP touched before fill
   * - Expires if live price drifted > 1.0 * ATR(14) away from entry
   * - Expires if ADX regime flips out of bounds
   */
  public checkSetupExpiration(
    setup: FutureSetup,
    livePrice: number,
    closedEntryCandles: Candle[],
    config?: Partial<ExchangeConfig>,
    nowMs = Date.now()
  ): SetupExpiryResult {
    const intervalMs = setup.candleIntervalMs || timeframeToIntervalMs(setup.timeframe || '1h');
    const createdMs = setup.signalCandleTime || new Date(setup.createdAt).getTime();
    const candlesElapsed = Math.max(0, Math.floor((nowMs - createdMs) / intervalMs));

    const maxCandles = setup.strategyType === 'MEAN_REV_B' ? 3 : 2;
    if (candlesElapsed >= maxCandles && !setup.hasOrderPlaced) {
      return {
        expired: true,
        reason: `EXPIRED: ${setup.strategyType === 'MEAN_REV_B' ? 'Strategy B' : 'Strategy A'} setup unfilled for ${candlesElapsed}/${maxCandles} candles.`,
        candlesElapsed,
      };
    }

    const atr = setup.atrAtSignal && setup.atrAtSignal > 0 ? setup.atrAtSignal : setup.entryPrice * 0.01;
    if (livePrice > 0 && Math.abs(livePrice - setup.entryPrice) > atr) {
      return {
        expired: true,
        reason: `EXPIRED: Price drifted > 1.0xATR ($${Math.abs(livePrice - setup.entryPrice).toFixed(4)} > $${atr.toFixed(4)}).`,
        candlesElapsed,
      };
    }

    const isLong = setup.direction === 'BUY/LONG';
    if (livePrice > 0) {
      if ((isLong && livePrice <= setup.sl) || (!isLong && livePrice >= setup.sl)) {
        return {
          expired: true,
          reason: `EXPIRED: Stop Loss ($${setup.sl}) touched prior to entry fill.`,
          candlesElapsed,
        };
      }
      if (setup.tp1 > 0 && ((isLong && livePrice >= setup.tp1) || (!isLong && livePrice <= setup.tp1))) {
        return {
          expired: true,
          reason: `EXPIRED: Target ($${setup.tp1}) touched prior to entry fill.`,
          candlesElapsed,
        };
      }
    }

    if (closedEntryCandles.length >= 30) {
      const adxSeries = calculateADXSeries(closedEntryCandles, 14).adx;
      const latestAdx = adxSeries[adxSeries.length - 1];
      const adxTrendMin = config?.adxTrendMin ?? 25;
      const adxMeanRevMax = config?.adxMeanRevMax ?? 20;

      if (setup.strategyType === 'TREND_A' && latestAdx < adxTrendMin) {
        return {
          expired: true,
          reason: `EXPIRED: ADX regime flipped below ${adxTrendMin} (${latestAdx.toFixed(1)}).`,
          candlesElapsed,
        };
      }
      if (setup.strategyType === 'MEAN_REV_B' && latestAdx > adxMeanRevMax) {
        return {
          expired: true,
          reason: `EXPIRED: ADX regime flipped above ${adxMeanRevMax} (${latestAdx.toFixed(1)}).`,
          candlesElapsed,
        };
      }
    }

    return { expired: false, candlesElapsed };
  }

  /**
   * Closed-candle Exit Evaluation for OPEN trades:
   * - Strategy A:
   *   1) Update Chandelier(22, 3*ATR) stop strictly in profit direction
   *   2) Exit if closed candle closes beyond EMA50 (Close < EMA50 for BUY, Close > EMA50 for SELL)
   *   3) Exit if closed candle violates updated Chandelier/SL
   * - Strategy B:
   *   1) Time Stop: exit if target not hit within `timeStopCandles` (default 12) closed candles
   */
  public evaluateOpenTradeClosedCandle(
    trade: TradeRecord,
    closedCandles: Candle[],
    config?: Partial<ExchangeConfig>
  ): ClosedCandleTradeExitResult {
    const lastEvaluated = trade.lastCandleTimeEvaluated || new Date(trade.createdAt).getTime();
    if (!closedCandles || closedCandles.length < 25) {
      return {
        shouldExit: false,
        candlesHeld: trade.candlesHeld || 0,
        lastCandleTimeEvaluated: lastEvaluated,
      };
    }

    const latestCandle = closedCandles[closedCandles.length - 1];
    if (latestCandle.time <= lastEvaluated) {
      return {
        shouldExit: false,
        candlesHeld: trade.candlesHeld || 0,
        lastCandleTimeEvaluated: lastEvaluated,
      };
    }

    // Count newly closed candles since trade creation / last evaluation
    const entryTimeMs = new Date(trade.createdAt).getTime();
    const newCandlesCount = closedCandles.filter(
      (c) => c.time > Math.max(lastEvaluated, entryTimeMs)
    ).length;
    const candlesHeld = (trade.candlesHeld || 0) + Math.max(1, newCandlesCount);

    const isLong = trade.side === 'BUY';
    const inferStrategyB =
      trade.strategyType === 'MEAN_REV_B' ||
      (trade.strategy || '').toLowerCase().includes('mean reversion');

    if (inferStrategyB) {
      const maxTimeStop = trade.timeStopCandles || config?.timeStopCandles || 12;
      if (candlesHeld >= maxTimeStop) {
        return {
          shouldExit: true,
          exitReason: 'TIME_STOP',
          exitPrice: latestCandle.close,
          candlesHeld,
          lastCandleTimeEvaluated: latestCandle.time,
          notes: `Strategy B Time Stop triggered (${candlesHeld}/${maxTimeStop} closed candles without TP hit).`,
        };
      }
      return {
        shouldExit: false,
        candlesHeld,
        lastCandleTimeEvaluated: latestCandle.time,
      };
    }

    // Strategy A (Trend Following): Chandelier trailing + EMA50 close exit
    const closes = closedCandles.map((c) => c.close);
    const atrArr = calculateATR(closedCandles, 14);
    const ema50Arr = calculateEMA(closes, 50);
    const idx = closedCandles.length - 1;
    const atr = atrArr[idx] || trade.atrAtEntry || 0;
    const ema50 = ema50Arr[idx] || latestCandle.close;

    const hh22 = highestHighAt(closedCandles, idx, 22);
    const ll22 = lowestLowAt(closedCandles, idx, 22);
    const rawChandelier = isLong ? hh22 - 3 * atr : ll22 + 3 * atr;
    const roundedChandelier = roundToTickSize(rawChandelier, trade.tickSize);

    // Trailing stop moves strictly in profit direction only
    let updatedSl = trade.sl;
    let updatedChandelier = trade.chandelierStop ?? trade.sl;
    if (isLong && roundedChandelier > updatedSl) {
      updatedSl = roundedChandelier;
      updatedChandelier = roundedChandelier;
    } else if (!isLong && roundedChandelier > 0 && (updatedSl <= 0 || roundedChandelier < updatedSl)) {
      updatedSl = roundedChandelier;
      updatedChandelier = roundedChandelier;
    }

    // Check EMA50 exit on closed candle
    if ((isLong && latestCandle.close < ema50) || (!isLong && latestCandle.close > ema50)) {
      return {
        shouldExit: true,
        exitReason: 'EMA50_EXIT',
        exitPrice: latestCandle.close,
        newSl: updatedSl,
        newChandelierStop: updatedChandelier,
        candlesHeld,
        lastCandleTimeEvaluated: latestCandle.time,
        notes: `Strategy A EMA50 Exit: Closed at $${latestCandle.close} ${isLong ? '<' : '>'} EMA50 ($${roundToTickSize(ema50, trade.tickSize)}).`,
      };
    }

    // Check Chandelier trailing stop violation on closed candle
    if ((isLong && latestCandle.close <= updatedSl) || (!isLong && updatedSl > 0 && latestCandle.close >= updatedSl)) {
      return {
        shouldExit: true,
        exitReason: 'CHANDELIER_STOP',
        exitPrice: latestCandle.close,
        newSl: updatedSl,
        newChandelierStop: updatedChandelier,
        candlesHeld,
        lastCandleTimeEvaluated: latestCandle.time,
        notes: `Strategy A Chandelier Stop Exit at $${latestCandle.close} (Stop $${updatedSl}).`,
      };
    }

    return {
      shouldExit: false,
      newSl: updatedSl !== trade.sl ? updatedSl : undefined,
      newChandelierStop: updatedChandelier,
      candlesHeld,
      lastCandleTimeEvaluated: latestCandle.time,
    };
  }
}
