const { getDb } = require('../db/mongo');

async function upsertCustomer(customer) {
  const db = getDb();
  const now = new Date();
  const doc = { ...customer, updated_at: now };
  const created_at = doc.created_at || now;
  // Don't include created_at in $set to avoid conflict with $setOnInsert
  const { created_at: _c, ...setDoc } = doc;
  const res = await db.collection('customers').updateOne(
    { customer_id: doc.customer_id },
    { $set: setDoc, $setOnInsert: { created_at } },
    { upsert: true }
  );
  return await db.collection('customers').findOne({ customer_id: doc.customer_id });
}

async function getCustomerById(customerId) {
  const db = getDb();
  return db.collection('customers').findOne({ customer_id: customerId });
}

// --- View-model normalization -------------------------------------------
// Customer documents in this collection come from two different producers:
// the New Prediction flow (camelCase keys, e.g. tenureMonths, monthlyCharges,
// contract: "Month-to-month") and older/manually-inserted records that used
// the ML-mapped snake_case shape (tenure, monthlycharges, contract:
// "month_to_month"). Both are read here rather than assuming one shape.

const CONTRACT_DISPLAY = { month_to_month: 'Month-to-month', one_year: 'One year', two_year: 'Two year' };
const PAYMENT_DISPLAY = { credit_card: 'Credit Card', electronic_check: 'UPI', bank_transfer: 'Net Banking', mailed_check: 'Net Banking' };
const EDUCATION_DISPLAY = { high_school: 'High School', bachelors: "Bachelor's", masters: "Master's", phd: 'PhD', diploma: 'Diploma' };
const MARITAL_DISPLAY = { single: 'Single', married: 'Married', divorced: 'Divorced' };
const RISK_DISPLAY = { HIGH: 'High', MEDIUM: 'Medium', LOW: 'Low' };

function displayOrMap(val, map, fallback) {
  if (val === null || val === undefined || val === '') return fallback;
  const mapped = map[String(val).toLowerCase()];
  return mapped || String(val);
}

function yesNo(val, fallback) {
  if (val === null || val === undefined) return fallback;
  if (typeof val === 'number') return val ? 'Yes' : 'No';
  if (typeof val === 'boolean') return val ? 'Yes' : 'No';
  return String(val);
}

function num(val, fallback) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

// Best-effort only: has_internet_service is a 0/1 flag with no way to recover
// which internet type ("Fiber" vs "DSL") the customer originally had.
function internetService(f) {
  if (f.internetService) return f.internetService;
  if (f.has_internet_service === 0) return 'None';
  if (f.has_internet_service === 1) return 'Fiber';
  return 'None';
}

function normalizeFeatures(f = {}) {
  return {
    age: num(f.age, 0),
    gender: f.gender || 'Other',
    education: displayOrMap(f.education, EDUCATION_DISPLAY, "Bachelor's"),
    maritalStatus: displayOrMap(f.maritalStatus ?? f.marital_status, MARITAL_DISPLAY, 'Single'),
    dependents: num(f.dependents, 0),
    tenureMonths: num(f.tenureMonths ?? f.tenure, 0),
    contract: displayOrMap(f.contract, CONTRACT_DISPLAY, 'Month-to-month'),
    paymentMethod: displayOrMap(f.paymentMethod ?? f.payment_method, PAYMENT_DISPLAY, 'Credit Card'),
    paperlessBilling: yesNo(f.paperlessBilling ?? f.paperless_billing, 'Yes'),
    internetService: internetService(f),
    phoneService: yesNo(f.phoneService ?? f.has_phone_service, 'Yes'),
    onlineSecurity: yesNo(f.onlineSecurity ?? f.has_online_security, 'No'),
    onlineBackup: yesNo(f.onlineBackup ?? f.has_online_backup, 'No'),
    deviceProtection: yesNo(f.deviceProtection ?? f.has_device_protection, 'No'),
    techSupport: yesNo(f.techSupport ?? f.has_tech_support, 'No'),
    streamingTv: yesNo(f.streamingTv ?? f.has_streaming_tv, 'No'),
    streamingMovies: yesNo(f.streamingMovies ?? f.has_streaming_movies, 'No'),
    annualIncome: num(f.annualIncome ?? f.annual_income, 0),
    monthlyCharges: num(f.monthlyCharges ?? f.monthlycharges, 0),
    totalCharges: num(f.totalCharges ?? f.totalcharges, 0),
    satisfaction: num(f.satisfaction ?? f.customer_satisfaction, 3),
    complaints: num(f.complaints ?? f.num_complaints, 0),
    serviceCalls: num(f.serviceCalls ?? f.num_service_calls, 0),
    latePayments: num(f.latePayments ?? f.late_payments, 0),
    avgMonthlyGb: num(f.avgMonthlyGb ?? f.avg_monthly_gb, 0),
    daysSinceLastInteraction: num(f.daysSinceLastInteraction ?? f.days_since_last_interaction, 0),
    creditScore: num(f.creditScore ?? f.credit_score, 0),
  };
}

// Builds the frontend `Customer` shape from a customer doc + its most recent
// prediction (may be undefined if the customer has never been scored).
// Fields with no real backing data (name/email/phone, and the
// recommendation/offer/priority fields) are left as the same static
// placeholders the existing New Prediction flow already uses
// (see frontend/src/services/customerService.ts predictIndividual), so a
// customer looks identical right after prediction and when viewed later.
function buildCustomerView(customerDoc, latestPrediction) {
  const f = normalizeFeatures(customerDoc.features || {});
  const hasPrediction = !!latestPrediction;
  const probability = hasPrediction ? (latestPrediction.calibrated_probability ?? latestPrediction.raw_probability ?? 0) : 0;
  const explanation = hasPrediction ? latestPrediction.explanation : null;
  const drivers = explanation
    ? [...(explanation.top_positive_factors || []), ...(explanation.top_negative_factors || [])].map((x) => ({
        label: `${x.feature}${x.value !== undefined && x.value !== null ? `: ${x.value}` : ''}`,
        weight: x.shap_value,
      }))
    : [];
  const lastPredictionDate = hasPrediction
    ? new Date(latestPrediction.created_at).toISOString()
    : new Date(customerDoc.updated_at || customerDoc.created_at || Date.now()).toISOString();

  return {
    customerId: customerDoc.customer_id,
    name: '',
    email: '',
    phone: '',
    ...f,
    churnProbability: probability,
    riskLevel: hasPrediction ? (RISK_DISPLAY[latestPrediction.risk_level] || 'Low') : 'Low',
    willChurn: hasPrediction ? latestPrediction.prediction === 1 : false,
    lastPredictionDate,
    recommendedAction: 'No Action',
    recommendedOffer: '',
    reasonCode: '',
    retentionPriority: 50,
    drivers,
    offerStatus: 'None',
    estimatedValue: 0,
    hasPrediction,
  };
}

function escapeRegex(s) {
  return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const RISK_QUERY = { High: 'HIGH', Medium: 'MEDIUM', Low: 'LOW' };

function inTenureBucket(months, bucket) {
  if (bucket === '0-6 months') return months <= 6;
  if (bucket === '7-12 months') return months >= 7 && months <= 12;
  if (bucket === '13-24 months') return months >= 13 && months <= 24;
  if (bucket === '25+ months') return months >= 25;
  return true;
}

// Search/list customers, enriched with each customer's latest prediction.
//
// Text search, risk level and churn status filter at the MongoDB level
// (indexed / cheap). Contract, payment method and tenure-bucket filters run
// in-app on the resulting (capped) window because those values live inside
// a `features` sub-document that currently has two different key-naming
// shapes (see normalizeFeatures above) and can't be matched reliably with a
// single Mongo query without a schema migration. FETCH_CAP bounds this to a
// safe size regardless of collection growth — it never scans the full
// customers collection into memory.
const FETCH_CAP = 5000;

async function listCustomers({ q, risk, contract, paymentMethod, tenure, churnStatus, sortBy, page = 1, limit = 50 } = {}) {
  const db = getDb();
  const match = {};
  if (q) match.customer_id = { $regex: escapeRegex(q), $options: 'i' };

  const pipeline = [
    { $match: match },
    {
      $lookup: {
        from: 'predictions',
        let: { cid: '$customer_id' },
        pipeline: [
          { $match: { $expr: { $eq: ['$customer_id', '$$cid'] } } },
          { $sort: { created_at: -1 } },
          { $limit: 1 },
        ],
        as: 'latestPrediction',
      },
    },
    { $unwind: { path: '$latestPrediction', preserveNullAndEmptyArrays: true } },
  ];

  if (risk && risk !== 'All') {
    pipeline.push({ $match: { 'latestPrediction.risk_level': RISK_QUERY[risk] || risk } });
  }
  if (churnStatus && churnStatus !== 'All') {
    pipeline.push({ $match: { 'latestPrediction.prediction': churnStatus === 'Will Churn' ? 1 : 0 } });
  }
  if (sortBy === 'probability') {
    pipeline.push({ $sort: { 'latestPrediction.calibrated_probability': -1 } });
  }
  pipeline.push({ $limit: FETCH_CAP });

  const rows = await db.collection('customers').aggregate(pipeline).toArray();
  let items = rows.map((r) => buildCustomerView(r, r.latestPrediction));

  if (contract && contract !== 'All') items = items.filter((c) => c.contract === contract);
  if (paymentMethod && paymentMethod !== 'All') items = items.filter((c) => c.paymentMethod === paymentMethod);
  if (tenure && tenure !== 'All') items = items.filter((c) => inTenureBucket(c.tenureMonths, tenure));

  if (sortBy === 'name') items.sort((a, b) => a.customerId.localeCompare(b.customerId));
  else if (sortBy === 'tenure') items.sort((a, b) => b.tenureMonths - a.tenureMonths);

  const total = items.length;
  const start = (page - 1) * limit;
  const paged = items.slice(start, start + limit);

  return { items: paged, total, page, limit };
}

async function getCustomerView(customerId, latestPredictionLoader) {
  const db = getDb();
  const doc = await db.collection('customers').findOne({ customer_id: customerId });
  if (!doc) return null;
  const latest = await latestPredictionLoader(customerId);
  return buildCustomerView(doc, latest);
}

module.exports = { upsertCustomer, getCustomerById, listCustomers, buildCustomerView, getCustomerView };
