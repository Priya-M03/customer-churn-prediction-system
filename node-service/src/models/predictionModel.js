const { getDb } = require('../db/mongo');

async function insertPrediction(pred) {
  const db = getDb();
  const now = new Date();
  const doc = { ...pred, created_at: now };
  const r = await db.collection('predictions').insertOne(doc);
  return await db.collection('predictions').findOne({ _id: r.insertedId });
}

async function getPredictionsByCustomer(customerId, { page = 1, limit = 20 } = {}) {
  const db = getDb();
  const skip = (page - 1) * limit;
  const cursor = db.collection('predictions').find({ customer_id: customerId }).sort({ created_at: -1 }).skip(skip).limit(limit);
  const items = await cursor.toArray();
  return items;
}

async function getPredictionById(id) {
  const db = getDb();
  const { ObjectId } = require('mongodb');
  return db.collection('predictions').findOne({ _id: new ObjectId(id) });
}

async function getLatestPredictionForCustomer(customerId) {
  const db = getDb();
  const rows = await db.collection('predictions').find({ customer_id: customerId }).sort({ created_at: -1 }).limit(1).toArray();
  return rows[0] || null;
}

async function getRecentPredictions(limit = 50) {
  const db = getDb();
  return db.collection('predictions').find({}).sort({ created_at: -1 }).limit(limit).toArray();
}

async function getPredictionSummary() {
  const db = getDb();
  const col = db.collection('predictions');
  const [totalRuns, customerIds, highRiskFound, latest] = await Promise.all([
    col.countDocuments(),
    col.distinct('customer_id'),
    col.countDocuments({ risk_level: 'HIGH' }),
    col.find().sort({ created_at: -1 }).limit(1).toArray(),
  ]);
  return {
    totalRuns,
    customersAnalyzed: customerIds.length,
    highRiskFound,
    lastPrediction: latest[0]?.created_at ? new Date(latest[0].created_at).toISOString() : null,
  };
}

// Dashboard stats over a rolling window, compared against the prior window
// of equal length for the "change" percentages. Fetches a capped, indexed
// (created_at) slice rather than the whole collection, then buckets/compares
// in-app — the predictions collection only grows with actual usage (one doc
// per prediction made), not with the size of the raw 1M-row source dataset,
// so this stays small in practice.
const RANGE_DAYS = { 'Last 7 days': 7, 'Last 30 days': 30, 'Last 90 days': 90, 'This year': 365 };
const DASHBOARD_FETCH_CAP = 20000;

function pctChange(curr, prev) {
  if (prev === 0) return curr > 0 ? 100 : 0;
  return Math.round(((curr - prev) / prev) * 1000) / 10;
}

async function getDashboardStats(range) {
  const db = getDb();
  const days = RANGE_DAYS[range] || 30;
  const now = new Date();
  const currentStart = new Date(now.getTime() - days * 86400000);
  const previousStart = new Date(now.getTime() - 2 * days * 86400000);

  const docs = await db.collection('predictions')
    .find({ created_at: { $gte: previousStart } })
    .project({ created_at: 1, risk_level: 1, prediction: 1 })
    .sort({ created_at: -1 })
    .limit(DASHBOARD_FETCH_CAP)
    .toArray();

  const current = docs.filter((d) => new Date(d.created_at) >= currentStart);
  const previous = docs.filter((d) => new Date(d.created_at) < currentStart);
  const countBy = (arr, level) => arr.filter((d) => d.risk_level === level).length;

  const highRisk = countBy(current, 'HIGH');
  const mediumRisk = countBy(current, 'MEDIUM');
  const lowRisk = countBy(current, 'LOW');

  const bucketOrderKey = (d) => (days <= 7 ? d.toISOString().slice(0, 10) : d.toISOString().slice(0, 7));
  const bucketLabel = (d) => (days <= 7 ? d.toLocaleDateString('en-US', { weekday: 'short' }) : d.toLocaleDateString('en-US', { month: 'short' }));

  const buckets = new Map();
  for (const d of current) {
    const dt = new Date(d.created_at);
    const key = bucketOrderKey(dt);
    if (!buckets.has(key)) buckets.set(key, { month: bucketLabel(dt), predictions: 0, churn: 0, highRisk: 0 });
    const b = buckets.get(key);
    b.predictions += 1;
    if (d.prediction === 1) b.churn += 1;
    if (d.risk_level === 'HIGH') b.highRisk += 1;
  }
  const trend = [...buckets.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([, b]) => ({
      month: b.month,
      predictions: b.predictions,
      churnRate: b.predictions ? Math.round((b.churn / b.predictions) * 1000) / 10 : 0,
      highRisk: b.highRisk,
    }));

  return {
    totalPredictions: current.length,
    totalPredictionsChange: pctChange(current.length, previous.length),
    highRisk,
    highRiskChange: pctChange(highRisk, countBy(previous, 'HIGH')),
    mediumRisk,
    mediumRiskChange: pctChange(mediumRisk, countBy(previous, 'MEDIUM')),
    lowRisk,
    lowRiskChange: pctChange(lowRisk, countBy(previous, 'LOW')),
    riskDistribution: [
      { name: 'High Risk', value: highRisk },
      { name: 'Medium Risk', value: mediumRisk },
      { name: 'Low Risk', value: lowRisk },
    ],
    trend,
  };
}

module.exports = {
  insertPrediction,
  getPredictionsByCustomer,
  getPredictionById,
  getLatestPredictionForCustomer,
  getRecentPredictions,
  getPredictionSummary,
  getDashboardStats,
};
