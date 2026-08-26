const express = require('express');
const router = express.Router();
const { handlePredict } = require('./controllers/predictionController');
const { getCustomerById, listCustomers, buildCustomerView } = require('./models/customerModel');
const {
	getPredictionsByCustomer,
	getPredictionById,
	getLatestPredictionForCustomer,
	getRecentPredictions,
	getPredictionSummary,
	getDashboardStats,
} = require('./models/predictionModel');

router.post('/api/predictions', handlePredict);

// List / search customers, enriched with each customer's latest prediction.
router.get('/api/customers', async (req, res) => {
	try {
		const { q, risk, contract, paymentMethod, tenure, churnStatus, sortBy, page, limit } = req.query;
		const result = await listCustomers({
			q,
			risk,
			contract,
			paymentMethod,
			tenure,
			churnStatus,
			sortBy,
			page: parseInt(page || '1', 10),
			limit: parseInt(limit || '50', 10),
		});
		return res.json(result);
	} catch (e) {
		return res.status(500).json({ error: e.message });
	}
});

router.get('/api/dashboard/stats', async (req, res) => {
	try {
		const stats = await getDashboardStats(req.query.range);
		return res.json(stats);
	} catch (e) {
		return res.status(500).json({ error: e.message });
	}
});

router.get('/api/predictions/recent', async (req, res) => {
	try {
		const limit = parseInt(req.query.limit || '50', 10);
		const [items, summary] = await Promise.all([getRecentPredictions(limit), getPredictionSummary()]);
		return res.json({ items, summary });
	} catch (e) {
		return res.status(500).json({ error: e.message });
	}
});

// Additional read endpoints
router.get('/api/customers/:customerId', async (req, res) => {
	try {
		const c = await getCustomerById(req.params.customerId);
		if (!c) return res.status(404).json({ error: 'customer not found' });
		const latest = await getLatestPredictionForCustomer(req.params.customerId);
		return res.json(buildCustomerView(c, latest));
	} catch (e) {
		return res.status(500).json({ error: e.message });
	}
});

router.get('/api/customers/:customerId/predictions', async (req, res) => {
	try {
		const page = parseInt(req.query.page || '1', 10);
		const limit = parseInt(req.query.limit || '20', 10);
		const items = await getPredictionsByCustomer(req.params.customerId, { page, limit });
		return res.json(items);
	} catch (e) {
		return res.status(500).json({ error: e.message });
	}
});

router.get('/api/predictions/:predictionId', async (req, res) => {
	try {
		const p = await getPredictionById(req.params.predictionId);
		if (!p) return res.status(404).json({ error: 'prediction not found' });
		return res.json(p);
	} catch (e) {
		return res.status(500).json({ error: e.message });
	}
});

module.exports = router;
