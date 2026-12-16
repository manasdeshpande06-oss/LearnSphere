import { useState, useEffect } from "react";
import { Eye, EyeOff, Sparkles } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import "./Auth.css";

const Auth = () => {
  const [activeTab, setActiveTab] = useState("login");
  const [showPassword, setShowPassword] = useState(false);
  const [formData, setFormData] = useState({
    email: "",
    password: "",
  });
  const [errors, setErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [demoPending, setDemoPending] = useState(false);
  const navigate = useNavigate();
  const { userLoggedIn, login, register, loginDemo } = useAuth();

  useEffect(() => {
    if (userLoggedIn) {
      navigate("/dashboard");
    }
  }, [userLoggedIn, navigate]);

  const validateEmail = (email) => /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
    if (errors[name] || errors.submit) {
      setErrors((prev) => ({ ...prev, [name]: "", submit: "" }));
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const newErrors = {};

    if (!formData.email) newErrors.email = "Email is required";
    else if (!validateEmail(formData.email)) newErrors.email = "Please enter a valid email";

    if (!formData.password) newErrors.password = "Password is required";
    else if (formData.password.length < 6)
      newErrors.password = "Password must be at least 6 characters";

    if (Object.keys(newErrors).length > 0) {
      setErrors(newErrors);
      return;
    }

    try {
      setLoading(true);
      if (activeTab === "signup") {
        await register(formData.email, formData.password);
      } else {
        await login(formData.email, formData.password);
      }
      navigate("/dashboard");
    } catch (error) {
      setErrors({ submit: error.message || "Authentication failed" });
    } finally {
      setLoading(false);
    }
  };

  const handleDemoLogin = async () => {
    try {
      setDemoPending(true);
      setErrors({});
      await loginDemo();
      navigate("/dashboard");
    } catch (error) {
      setErrors({ submit: error.message || "Demo login failed" });
    } finally {
      setDemoPending(false);
    }
  };

  return (
    <div className="auth-container">
      <div className="auth-illustration">
        <img src="/illustrations.svg" alt="Illustration" />
      </div>

      <div className="auth-form-container">
        <div className="auth-card">
          <div className="auth-header">
            <h1 className="auth-title">Welcome</h1>
            <p className="auth-subtitle">
              Sign in to LearnSphere AI to ingest sources, run grounded RAG Q&amp;A, and practice active recall.
            </p>
          </div>

          <div className="auth-tabs">
            <button
              type="button"
              className={`auth-tab ${activeTab === "login" ? "active" : ""}`}
              onClick={() => setActiveTab("login")}
            >
              Log in
            </button>
            <button
              type="button"
              className={`auth-tab ${activeTab === "signup" ? "active" : ""}`}
              onClick={() => setActiveTab("signup")}
            >
              Sign up
            </button>
          </div>

          <form onSubmit={handleSubmit} className="auth-form">
            <div className="form-group">
              <label htmlFor="email">E-mail</label>
              <input
                id="email"
                name="email"
                type="email"
                placeholder="student@learnsphere.ai"
                value={formData.email}
                onChange={handleInputChange}
                className={errors.email ? "error" : ""}
              />
              {errors.email && <span className="error-message">{errors.email}</span>}
            </div>

            <div className="form-group">
              <label htmlFor="password">Password</label>
              <div className="password-input-wrapper">
                <input
                  id="password"
                  name="password"
                  type={showPassword ? "text" : "password"}
                  placeholder="Enter password"
                  value={formData.password}
                  onChange={handleInputChange}
                  className={errors.password ? "error" : ""}
                />
                <button
                  type="button"
                  className="password-toggle"
                  onClick={() => setShowPassword(!showPassword)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff size={20} /> : <Eye size={20} />}
                </button>
              </div>
              {errors.password && <span className="error-message">{errors.password}</span>}
            </div>

            {errors.submit && <span className="error-message">{errors.submit}</span>}

            <button type="submit" className="submit-button" disabled={loading || demoPending}>
              {loading ? "Processing..." : activeTab === "login" ? "Log in" : "Sign up"}
            </button>
          </form>

          <div className="divider">
            <span>or</span>
          </div>

          <div className="social-buttons">
            <button
              type="button"
              className="social-button demo-login-btn"
              onClick={handleDemoLogin}
              disabled={loading || demoPending}
            >
              <Sparkles size={18} />
              {demoPending ? "Setting up your demo workspace..." : "Try Demo Account"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Auth;
