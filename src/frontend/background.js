/**
 * Material Science Particle Background
 * Simulates atoms and atomic bonds
 */

const canvas = document.getElementById('bg-canvas');
const ctx = canvas.getContext('2d');

let width, height;
let particles = [];

// Configuration
const config = {
    particleCount: 100, // Will be adjusted by screen size
    connectionDistance: 180,
    mouseDistance: 250,
    baseColor: 'hsla(220, 85%, 65%, 0.8)', // Lighter and more opaque
    accentColor: 'hsla(170, 75%, 55%, 0.8)', // Lighter and more opaque
    speed: 1.2,
    size: 4
};

class Particle {
    constructor() {
        this.x = Math.random() * width;
        this.y = Math.random() * height;
        this.vx = (Math.random() - 0.5) * config.speed;
        this.vy = (Math.random() - 0.5) * config.speed;
        this.size = Math.random() * config.size + 2; // Min size increased
        // Randomly assign type (Cu-like or Alloy element-like)
        this.isAccent = Math.random() > 0.7;
    }

    update() {
        this.x += this.vx;
        this.y += this.vy;

        // Bounce off edges
        if (this.x < 0 || this.x > width) this.vx *= -1;
        if (this.y < 0 || this.y > height) this.vy *= -1;
    }

    draw() {
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
        ctx.fillStyle = this.isAccent ? config.accentColor : config.baseColor;
        ctx.fill();
    }
}

function init() {
    console.log("Material Science Background Initialized");
    resize();
    createParticles();
    animate();
}

function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = width;
    canvas.height = height;

    // Adjust particle count for density
    config.particleCount = Math.floor((width * height) / 15000);
}

function createParticles() {
    particles = [];
    for (let i = 0; i < config.particleCount; i++) {
        particles.push(new Particle());
    }
}

function animate() {
    ctx.clearRect(0, 0, width, height);

    // Update and draw particles
    particles.forEach(p => {
        p.update();
        p.draw();
    });

    // Draw connections
    connectParticles();

    requestAnimationFrame(animate);
}

function connectParticles() {
    for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
            const dx = particles[i].x - particles[j].x;
            const dy = particles[i].y - particles[j].y;
            const distance = Math.sqrt(dx * dx + dy * dy);

            if (distance < config.connectionDistance) {
                const opacity = 1 - (distance / config.connectionDistance);
                ctx.strokeStyle = `rgba(100, 149, 237, ${opacity * 0.4})`; // More visible lines (0.2 -> 0.4)
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(particles[i].x, particles[i].y);
                ctx.lineTo(particles[j].x, particles[j].y);
                ctx.stroke();
            }
        }
    }
}

window.addEventListener('resize', () => {
    resize();
    createParticles();
});

// Initialize
init();
