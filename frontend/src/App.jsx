import React, { useState } from 'react';
import axios from 'axios';
import { Upload, FileText, CheckCircle, Briefcase, MapPin, DollarSign, Search, Loader2 } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

const API_URL = 'http://localhost:9988';

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setError(null);
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a CV file first.');
      return;
    }

    setLoading(true);
    setResults(null);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post(`${API_URL}/api/match`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setResults(response.data);
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to match CV. Is the server running?');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <motion.header
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <h1>AI Career Match</h1>
        <p>Intelligent CV-JD Matching powered by Semantic Search</p>
      </motion.header>

      <motion.section
        className="upload-section"
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.1 }}
      >
        <div className="dropzone" onClick={() => document.getElementById('cv-input').click()}>
          <input
            type="file"
            id="cv-input"
            hidden
            onChange={handleFileChange}
            accept=".pdf,.txt"
          />
          <Upload size={48} className="text-primary" style={{ marginBottom: '1rem', color: '#6366f1' }} />
          <h3>{file ? file.name : "Click or Drag CV here"}</h3>
          <p>Supports PDF and TXT files</p>
        </div>

        <div style={{ marginTop: '2rem' }}>
          <button
            className="btn"
            onClick={handleUpload}
            disabled={loading || !file}
          >
            {loading ? <Loader2 className="animate-spin" /> : <Search size={20} />}
            {loading ? "Analyzing..." : "Find Best Matches"}
          </button>
        </div>

        {error && (
          <p style={{ color: '#ef4444', marginTop: '1rem' }}>{error}</p>
        )}
      </motion.section>

      {results && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
        >
          <div className="candidate-info">
            <h4 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <CheckCircle size={18} color="#10b981" />
              Matched for: <span style={{ color: '#fff' }}>{results.candidate.name || 'Candidate'}</span>
              {results.candidate.position && ` (${results.candidate.position})`}
            </h4>
          </div>

          <div className="results-grid">
            <AnimatePresence>
              {results.results.map((job, index) => (
                <motion.div
                  key={job.job_id}
                  className="job-card"
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: index * 0.1 }}
                >
                  <div className="card-header">
                    <h3 className="job-title">{job.job_title}</h3>
                    <div className="score-badge">
                      {Math.round(job.scores.hybrid * 100)}% Match
                    </div>
                  </div>

                  <div className="company">
                    <Briefcase size={14} /> {job.company}
                  </div>
                  <div className="company" style={{ marginTop: '-0.5rem' }}>
                    <MapPin size={14} className="icon-muted" />
                    <span className="truncate" title={job.location}>{job.location}</span>
                  </div>
                  <div className="company" style={{ marginTop: '-0.5rem', color: '#10b981' }}>
                    <DollarSign size={14} /> {job.salary}
                  </div>

                  <ScoreBar label="Semantic Match" value={job.scores.semantic} />
                  <ScoreBar label="Skills Alignment" value={job.scores.keyword} />
                  <ScoreBar label="Role Fit" value={job.scores.title_match} />

                  <div className="skills-list">
                    {job.matched_skills.map((skill, i) => (
                      <span key={i} className="skill-tag">{skill}</span>
                    ))}
                  </div>
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        </motion.div>
      )}
    </div>
  );
}

function ScoreBar({ label, value }) {
  const percentage = Math.min(Math.max(value * 100, 0), 100);

  return (
    <div className="score-bar-container">
      <div className="score-label">
        <span>{label}</span>
        <span>{Math.round(percentage)}%</span>
      </div>
      <div className="progress-bg">
        <motion.div
          className="progress-fill"
          initial={{ width: 0 }}
          animate={{ width: `${percentage}%` }}
          transition={{ duration: 1, ease: "easeOut" }}
        />
      </div>
    </div>
  );
}

export default App;
