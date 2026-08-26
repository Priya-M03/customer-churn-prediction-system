const express = require('express');
const cors = require('cors');
const routes = require('./routes');
const { PORT } = require('./config');
const { connect } = require('./db/mongo');

const app = express();
app.use(cors());
app.use(express.json());
app.use(routes);

if (require.main === module) {
  connect().catch((err) => console.warn('Warning: MongoDB connection failed at startup', err.message));
  app.listen(PORT, () => console.log(`Node proxy listening on ${PORT}`));
}

module.exports = app;
