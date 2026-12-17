import React from 'react';
import { 
  BeakerIcon, 
  ChartBarIcon, 
  ShieldCheckIcon,
  AcademicCapIcon,
  CodeBracketIcon,
  CpuChipIcon 
} from '@heroicons/react/24/outline';

const About = () => {
  const features = [
    {
      icon: BeakerIcon,
      title: 'Deep Learning Model',
      description: 'ResNet50 architecture trained on 50,000+ images from CIFAKE and Tiny GenImage datasets',
    },
    {
      icon: ChartBarIcon,
      title: '97.22% Accuracy',
      description: 'Achieved 97.22% accuracy on CIFAKE test set and 91.70% on unseen AI generators',
    },
    {
      icon: ShieldCheckIcon,
      title: 'Explainable AI',
      description: 'GradCAM heatmaps show which image regions influenced the model\'s decision',
    },
    {
      icon: AcademicCapIcon,
      title: 'Research-Grade',
      description: 'Built for final year BTech project with potential for research publication',
    },
    {
      icon: CodeBracketIcon,
      title: 'Production Ready',
      description: 'FastAPI backend with React frontend, ready for deployment',
    },
    {
      icon: CpuChipIcon,
      title: 'Real-time Detection',
      description: 'Get predictions with heatmaps in under 100ms on GPU',
    },
  ];

  const team = [
    {
      name: 'Your Name',
      role: 'Lead Developer',
      description: 'BTech Final Year Student',
    },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 py-8">
      {/* Hero Section */}
      <div className="text-center mb-12">
        <h1 className="text-4xl font-bold text-gray-900 mb-4">
          CIFAKE: Detection and Explainable Identification of AI-Generated Images
        </h1>
        <p className="text-xl text-gray-600 max-w-3xl mx-auto">
          A complete end-to-end system for detecting AI-generated images with explainable AI,
          built with deep learning and modern web technologies.
        </p>
      </div>

      {/* Project Overview */}
      <div className="card mb-12">
        <h2 className="text-2xl font-bold mb-4">Project Overview</h2>
        <p className="text-gray-700 mb-4">
          Recent advancements in generative AI such as GANs and diffusion models have made it possible
          to generate highly realistic synthetic images. These images can be used for harmful purposes
          such as deepfake creation, identity forgery, digital misinformation, and fake media generation.
        </p>
        <p className="text-gray-700">
          This project addresses the need for a complete, explainable, and robust detection system that
          not only detects AI-generated images but also explains its decisions, generalizes to unseen
          AI generators, and provides a user-friendly dashboard with prediction history and analytics.
        </p>
      </div>

      {/* Features Grid */}
      <h2 className="text-2xl font-bold mb-6">Key Features</h2>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6 mb-12">
        {features.map((feature, index) => {
          const Icon = feature.icon;
          return (
            <div key={index} className="card hover:shadow-lg transition-shadow">
              <div className="flex items-start space-x-4">
                <div className="bg-primary-100 p-3 rounded-lg">
                  <Icon className="h-6 w-6 text-primary-600" />
                </div>
                <div>
                  <h3 className="font-semibold text-lg mb-2">{feature.title}</h3>
                  <p className="text-gray-600 text-sm">{feature.description}</p>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Technology Stack */}
      <div className="card mb-12">
        <h2 className="text-2xl font-bold mb-4">Technology Stack</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div>
            <h3 className="font-semibold text-primary-600 mb-2">Frontend</h3>
            <ul className="space-y-1 text-gray-600">
              <li>• React + Vite</li>
              <li>• Tailwind CSS</li>
              <li>• Recharts</li>
              <li>• Axios</li>
            </ul>
          </div>
          <div>
            <h3 className="font-semibold text-primary-600 mb-2">Backend</h3>
            <ul className="space-y-1 text-gray-600">
              <li>• FastAPI</li>
              <li>• PyTorch</li>
              <li>• SQLite</li>
              <li>• GradCAM</li>
            </ul>
          </div>
          <div>
            <h3 className="font-semibold text-primary-600 mb-2">ML/AI</h3>
            <ul className="space-y-1 text-gray-600">
              <li>• ResNet50</li>
              <li>• Transfer Learning</li>
              <li>• Data Augmentation</li>
              <li>• Explainable AI</li>
            </ul>
          </div>
        </div>
      </div>

      {/* Performance Metrics */}
      <div className="card mb-12">
        <h2 className="text-2xl font-bold mb-4">Performance Metrics</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="text-center">
            <div className="text-3xl font-bold text-primary-600">97.22%</div>
            <div className="text-sm text-gray-500">CIFAKE Accuracy</div>
          </div>
          <div className="text-center">
            <div className="text-3xl font-bold text-primary-600">91.70%</div>
            <div className="text-sm text-gray-500">Generalization</div>
          </div>
          <div className="text-center">
            <div className="text-3xl font-bold text-primary-600">98.8%</div>
            <div className="text-sm text-gray-500">Recall (FAKE)</div>
          </div>
          <div className="text-center">
            <div className="text-3xl font-bold text-primary-600">95.7%</div>
            <div className="text-sm text-gray-500">Precision</div>
          </div>
        </div>
      </div>

      {/* Team */}
      <div className="card">
        <h2 className="text-2xl font-bold mb-4">Team</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {team.map((member, index) => (
            <div key={index} className="text-center">
              <div className="w-24 h-24 bg-primary-100 rounded-full mx-auto mb-3 flex items-center justify-center">
                <span className="text-3xl text-primary-600">👤</span>
              </div>
              <h3 className="font-semibold">{member.name}</h3>
              <p className="text-sm text-primary-600">{member.role}</p>
              <p className="text-sm text-gray-500 mt-1">{member.description}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Footer Note */}
      <div className="mt-12 text-center text-gray-500 text-sm">
        <p>© 2026 CIFAKE Detection Project. All rights reserved.</p>
        <p className="mt-1">Built with ❤️ for final year BTech project</p>
      </div>
    </div>
  );
};

export default About;