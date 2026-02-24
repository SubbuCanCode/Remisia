"""
KAIROS Web Application - Flask-based Interactive Dashboard
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_cors import CORS
import requests
import json
import os
from datetime import datetime
import logging
from typing import Dict, Any, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API Configuration
API_BASE_URL = os.getenv('KAIROS_API_URL', 'http://localhost:8001')


def create_app() -> Flask:
    """Create and configure Flask application"""
    app = Flask(__name__)
    app.secret_key = os.getenv('FLASK_SECRET_KEY', 'kairos-secret-key-change-in-production')
    CORS(app)
    
    # Configure app
    app.config['API_BASE_URL'] = API_BASE_URL
    app.config['DEBUG'] = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    
    # Register routes
    register_routes(app)
    register_error_handlers(app)
    
    return app


def register_routes(app: Flask):
    """Register all application routes"""
    
    @app.route('/')
    def index():
        """Main dashboard page"""
        return render_template('index.html', api_url=API_BASE_URL)
    
    @app.route('/dashboard')
    def dashboard():
        """Main dashboard page (alias for /)"""
        return render_template('dashboard.html', api_url=API_BASE_URL)
    
    @app.route('/analyze')
    def analyze():
        """Patient analysis page"""
        return render_template('analyze.html', api_url=API_BASE_URL)
    
    @app.route('/batch')
    def batch():
        """Batch analysis page"""
        return render_template('batch.html', api_url=API_BASE_URL)
    
    @app.route('/explain')
    def explain():
        """Model explainability page"""
        return render_template('explain.html', api_url=API_BASE_URL)
    
    @app.route('/models')
    def models():
        """Model management page"""
        return render_template('models.html', api_url=API_BASE_URL)
    
    @app.route('/docs')
    def docs():
        """Documentation page"""
        return render_template('docs.html', api_url=API_BASE_URL)
    
    # API proxy routes
    @app.route('/api/health')
    def api_health():
        """Proxy for API health check"""
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=10)
            return jsonify(response.json()), response.status_code
        except requests.exceptions.RequestException as e:
            logger.error(f"API health check failed: {e}")
            return jsonify({
                "status": "error",
                "message": "Unable to connect to KAIROS API",
                "timestamp": datetime.now().isoformat()
            }), 500
    
    @app.route('/api/validate', methods=['POST'])
    def api_validate():
        """Proxy for data validation"""
        try:
            response = requests.post(
                f"{API_BASE_URL}/validate",
                json=request.get_json(),
                timeout=30
            )
            return jsonify(response.json()), response.status_code
        except requests.exceptions.RequestException as e:
            logger.error(f"Data validation failed: {e}")
            return jsonify({
                "error": "VALIDATION_ERROR",
                "message": f"Validation request failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }), 500
    
    @app.route('/api/analyze/<analysis_type>', methods=['POST'])
    def api_analyze(analysis_type: str):
        """Proxy for analysis endpoints"""
        valid_types = ['survival', 'subtype', 'drug-response', 'treatment', 'comprehensive']
        
        if analysis_type not in valid_types:
            return jsonify({
                "error": "INVALID_ANALYSIS_TYPE",
                "message": f"Invalid analysis type: {analysis_type}",
                "valid_types": valid_types,
                "timestamp": datetime.now().isoformat()
            }), 400
        
        try:
            endpoint = f"{API_BASE_URL}/analyze/{analysis_type}"
            response = requests.post(
                endpoint,
                json=request.get_json(),
                timeout=60
            )
            return jsonify(response.json()), response.status_code
        except requests.exceptions.RequestException as e:
            logger.error(f"Analysis request failed: {e}")
            return jsonify({
                "error": "ANALYSIS_ERROR",
                "message": f"Analysis request failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }), 500
    
    @app.route('/api/batch', methods=['POST'])
    def api_batch():
        """Proxy for batch analysis"""
        try:
            response = requests.post(
                f"{API_BASE_URL}/analyze/batch",
                json=request.get_json(),
                timeout=120
            )
            return jsonify(response.json()), response.status_code
        except requests.exceptions.RequestException as e:
            logger.error(f"Batch analysis failed: {e}")
            return jsonify({
                "error": "BATCH_ERROR",
                "message": f"Batch analysis failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }), 500
    
    @app.route('/api/explain/features/<analysis_type>', methods=['POST'])
    def api_explain(analysis_type: str):
        """Proxy for feature importance"""
        valid_types = ['survival', 'subtype', 'drug-response', 'treatment']
        
        if analysis_type not in valid_types:
            return jsonify({
                "error": "INVALID_ANALYSIS_TYPE",
                "message": f"Invalid analysis type: {analysis_type}",
                "valid_types": valid_types,
                "timestamp": datetime.now().isoformat()
            }), 400
        
        try:
            response = requests.post(
                f"{API_BASE_URL}/explain/features/{analysis_type}",
                json=request.get_json(),
                timeout=30
            )
            return jsonify(response.json()), response.status_code
        except requests.exceptions.RequestException as e:
            logger.error(f"Feature importance request failed: {e}")
            return jsonify({
                "error": "EXPLANATION_ERROR",
                "message": f"Feature importance request failed: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }), 500
    
    @app.route('/api/status')
    def api_status():
        """Proxy for API status"""
        try:
            response = requests.get(f"{API_BASE_URL}/status", timeout=10)
            return jsonify(response.json()), response.status_code
        except requests.exceptions.RequestException as e:
            logger.error(f"API status check failed: {e}")
            return jsonify({
                "status": "error",
                "message": "Unable to connect to KAIROS API",
                "timestamp": datetime.now().isoformat()
            }), 500


def register_error_handlers(app: Flask):
    """Register error handlers"""
    
    @app.errorhandler(404)
    def not_found(error):
        return render_template('404.html'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Internal server error: {error}")
        return render_template('500.html'), 500
    
    @app.errorhandler(Exception)
    def handle_exception(error):
        logger.error(f"Unhandled exception: {error}")
        return render_template('500.html'), 500


if __name__ == '__main__':
    app = create_app()
    app.run(
        host='0.0.0.0',
        port=5001,
        debug=True
    )
