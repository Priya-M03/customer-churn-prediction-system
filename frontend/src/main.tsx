import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css';

const savedTheme = localStorage.getItem('churn-theme');
const useDarkTheme = savedTheme ? savedTheme === 'dark' : true;
document.documentElement.classList.toggle('dark', useDarkTheme);
if (!savedTheme) localStorage.setItem('churn-theme', 'dark');

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
