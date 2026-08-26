const Joi = require('joi');
const path = require('path');
const fs = require('fs');
const { predict } = require('../mlClient');
const { connect, getDb } = require('../db/mongo');
const { upsertCustomer } = require('../models/customerModel');
const { insertPrediction } = require('../models/predictionModel');

const meta = JSON.parse(fs.readFileSync(path.resolve(__dirname, '..', '..', 'config', 'feature_metadata.json'), 'utf8'));
const rawCols = meta.raw_input_columns_required || [];

// Allow flexible incoming feature shapes from the frontend (compact form).
// We'll map frontend fields to the model's required raw feature names below,
// compute engineered fields when possible, and fill missing values from
// the metadata medians.
const schema = Joi.object({
  customer_id: Joi.string().optional(),
  // features may be partial (frontend compact form) — validate as object
  features: Joi.object().required().unknown(true)
});

async function handlePredict(req, res) {
  const { error, value } = schema.validate(req.body);
  if (error) {
    return res.status(400).json({ error: error.message });
  }

  // Ensure DB connected, but allow operation to continue even if DB down (fail-safe)
  try {
    await connect();
  } catch (dbErr) {
    console.warn('Warning: MongoDB connection failed', dbErr.message);
  }

  try {
    // Map and expand frontend features into the model's raw input schema.
    const incoming = value.features || {};

    const medians = meta.imputation_medians || {};

    // Helper mappers
    const toNum = (v, fallback) => (v === null || v === undefined || v === '' ? fallback : Number(v));
    const yesNoToFlag = (v) => (String(v).toLowerCase() === 'yes' || v === true ? 1 : 0);

    // Map frontend keys to raw feature names
    const mapped = {};
    mapped.age = toNum(incoming.age, medians.age);
    mapped.annual_income = toNum(incoming.annualIncome ?? incoming.annual_income, medians.annual_income);
    mapped.dependents = toNum(incoming.dependents, medians.dependents);
    mapped.tenure = toNum(incoming.tenureMonths ?? incoming.tenure, medians.tenure);
    mapped.senior_citizen = toNum(incoming.seniorCitizen ?? incoming.senior_citizen ?? 0, medians.senior_citizen);
    mapped.monthlycharges = toNum(incoming.monthlyCharges ?? incoming.monthlycharges, medians.monthlycharges);
    mapped.totalcharges = toNum(incoming.totalCharges ?? incoming.totalcharges, medians.totalcharges);
    mapped.num_services = toNum(incoming.num_services ?? incoming.numServices, medians.num_services);
    mapped.has_phone_service = yesNoToFlag(incoming.phoneService ?? incoming.has_phone_service ?? 'Yes');
    mapped.has_internet_service = incoming.internetService === 'None' ? 0 : 1;
    mapped.has_online_security = yesNoToFlag(incoming.onlineSecurity ?? incoming.has_online_security ?? 'No');
    mapped.has_online_backup = yesNoToFlag(incoming.onlineBackup ?? incoming.has_online_backup ?? 'No');
    mapped.has_device_protection = yesNoToFlag(incoming.deviceProtection ?? incoming.has_device_protection ?? 'No');
    mapped.has_tech_support = yesNoToFlag(incoming.techSupport ?? incoming.has_tech_support ?? 'No');
    mapped.has_streaming_tv = yesNoToFlag(incoming.streamingTv ?? incoming.has_streaming_tv ?? 'No');
    mapped.has_streaming_movies = yesNoToFlag(incoming.streamingMovies ?? incoming.has_streaming_movies ?? 'No');
    mapped.customer_satisfaction = toNum(incoming.satisfaction ?? incoming.customer_satisfaction, medians.customer_satisfaction);
    mapped.num_complaints = toNum(incoming.complaints ?? incoming.num_complaints, medians.num_complaints);
    mapped.num_service_calls = toNum(incoming.serviceCalls ?? incoming.num_service_calls, medians.num_service_calls);
    mapped.late_payments = toNum(incoming.latePayments ?? incoming.late_payments, medians.late_payments);
    mapped.avg_monthly_gb = toNum(incoming.avgMonthlyGb ?? incoming.avg_monthly_gb, medians.avg_monthly_gb);
    mapped.days_since_last_interaction = toNum(incoming.daysSinceLastInteraction ?? incoming.days_since_last_interaction, medians.days_since_last_interaction);
    mapped.credit_score = toNum(incoming.creditScore ?? incoming.credit_score, medians.credit_score);

    // Contract mapping
    const contractMap = { 'Month-to-month': 'month_to_month', 'One year': 'one_year', 'Two year': 'two_year', 'month_to_month': 'month_to_month', 'one_year': 'one_year', 'two_year': 'two_year' };
    mapped.contract = contractMap[incoming.contract] || contractMap[incoming.contract?.toString()] || medians.contract;

    // Payment method mapping
    const paymentMap = { 'Credit Card': 'credit_card', 'UPI': 'electronic_check', 'Net Banking': 'bank_transfer', 'Debit Card': 'credit_card', 'credit_card': 'credit_card', 'bank_transfer': 'bank_transfer', 'electronic_check': 'electronic_check', 'mailed_check': 'mailed_check' };
    mapped.payment_method = paymentMap[incoming.paymentMethod] || paymentMap[incoming.payment_method] || medians.payment_method;

    mapped.paperless_billing = (incoming.paperlessBilling ?? incoming.paperless_billing) || medians.paperless_billing;

    // Gender mapping — the model's categories are exactly "Female"/"Male"/"Other"
    // (see ml-service/model/feature_metadata.json categorical_categories.gender),
    // which already matches the frontend's Customer['gender'] values verbatim.
    mapped.gender = (incoming.gender ?? incoming.gender_raw) || medians.gender;

    // Education mapping — model categories are lowercase/snake-case:
    // 'bachelor' | 'college' | 'high_school' | 'master' | 'phd'. The frontend
    // sends display labels ("Bachelor's", "Master's", "PhD", "High School").
    // A value with no clean canonical match (e.g. "Diploma", which the model
    // was never trained on) is passed through unchanged rather than invented —
    // the fitted OneHotEncoder already handles unrecognized categories safely
    // (encodes as all-zeros for that feature instead of erroring).
    const educationMap = {
      'High School': 'high_school', "Bachelor's": 'bachelor', "Master's": 'master', 'PhD': 'phd', 'College': 'college',
      high_school: 'high_school', bachelor: 'bachelor', college: 'college', master: 'master', phd: 'phd',
    };
    const educationIn = incoming.education ?? incoming.education_raw;
    mapped.education = educationMap[educationIn] || educationIn || medians.education;

    // Marital status mapping — model categories are lowercase:
    // 'divorced' | 'married' | 'single' | 'widowed'.
    const maritalMap = {
      Single: 'single', Married: 'married', Divorced: 'divorced', Widowed: 'widowed',
      single: 'single', married: 'married', divorced: 'divorced', widowed: 'widowed',
    };
    const maritalIn = incoming.maritalStatus ?? incoming.marital_status;
    mapped.marital_status = maritalMap[maritalIn] || maritalIn || medians.marital_status;

    // Engineered features: compute when possible, otherwise use medians
    const tenureVal = mapped.tenure || medians.tenure || 1;
    mapped.avg_monthly_spend = incoming.avg_monthly_spend ?? (mapped.totalcharges && tenureVal ? mapped.totalcharges / tenureVal : medians.avg_monthly_spend);
    mapped.complaint_per_month = incoming.complaint_per_month ?? (mapped.num_complaints && tenureVal ? mapped.num_complaints / tenureVal : medians.complaint_per_month);
    mapped.service_calls_per_month = incoming.service_calls_per_month ?? (mapped.num_service_calls && tenureVal ? mapped.num_service_calls / tenureVal : medians.service_calls_per_month);
    mapped.late_payment_ratio = incoming.late_payment_ratio ?? (mapped.late_payments && tenureVal ? mapped.late_payments / tenureVal : medians.late_payment_ratio);
    mapped.interaction_recency = incoming.interaction_recency ?? (mapped.days_since_last_interaction && tenureVal ? mapped.days_since_last_interaction / (tenureVal * 30 + 1) : medians.interaction_recency);

    // Signup date engineered defaults
    const now = new Date();
    mapped.signup_year = incoming.signup_year ?? now.getFullYear();
    mapped.signup_month = incoming.signup_month ?? (now.getMonth() + 1);
    mapped.signup_quarter = incoming.signup_quarter ?? (Math.floor(((mapped.signup_month - 1) / 3)) + 1);

    // Ensure all rawCols are present; if any still missing, use medians
    for (const c of rawCols) {
      if (mapped[c] === undefined || mapped[c] === null || Number.isNaN(mapped[c])) {
        mapped[c] = medians[c] !== undefined ? medians[c] : null;
      }
    }

    // Final payload to ML service
    const mlPayload = { customer_id: value.customer_id, features: mapped };

    const mlResp = await predict(mlPayload);

    // Persist customer and prediction if DB available
    try {
      const customerId = value.customer_id || `anon_${Date.now()}`;
      const customerDoc = { customer_id: customerId, features: value.features };
      try { await upsertCustomer(customerDoc); } catch (e) { console.warn('customer upsert failed', e.message); }

      const predDoc = {
        customer_id: customerId,
        model_version: mlResp.model_version || null,
        raw_probability: mlResp.raw_probability,
        calibrated_probability: mlResp.calibrated_probability,
        threshold: mlResp.threshold,
        prediction: mlResp.prediction,
        risk_level: mlResp.risk_level,
        explanation: mlResp.explanation || null,
        raw_response: mlResp
      };
      try { await insertPrediction(predDoc); } catch (e) { console.warn('prediction insert failed', e.message); }
    } catch (persistErr) {
      console.warn('Persistence error', persistErr.message);
    }

    return res.status(200).json(mlResp);
  } catch (err) {
    if (err.code === 'ECONNABORTED') {
      return res.status(504).json({ error: 'ML service request timed out' });
    }
    if (err.response) {
      // forward ML service response status and data
      return res.status(502).json({ error: 'ML service error', details: err.response.data });
    }
    return res.status(502).json({ error: 'ML service unavailable', details: err.message });
  }
}

module.exports = { handlePredict };
