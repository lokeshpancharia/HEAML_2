/**
 * Background Preview Logic
 */

const canvas = document.getElementById('bg-canvas');
const ctx = canvas.getContext('2d');
let width, height;
let animationId;
let currentTheme = 'atomic';
let particles = [];
let time = 0;

// Three.js specific
let renderer, scene, camera, moleculeGroup;

// Resize Handler
function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = width;
    canvas.height = height;

    if (renderer) {
        renderer.setSize(width, height);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
    }
}

window.addEventListener('resize', resize);
resize();

// ==========================================
// Theme 1: Atomic Network (Current)
// ==========================================
class AtomParticle {
    constructor() {
        this.x = Math.random() * width;
        this.y = Math.random() * height;
        this.vx = (Math.random() - 0.5) * 1.2;
        this.vy = (Math.random() - 0.5) * 1.2;
        this.size = Math.random() * 4 + 2;
        this.isAccent = Math.random() > 0.7;
    }

    update() {
        this.x += this.vx;
        this.y += this.vy;
        if (this.x < 0 || this.x > width) this.vx *= -1;
        if (this.y < 0 || this.y > height) this.vy *= -1;
    }

    draw() {
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
        ctx.fillStyle = this.isAccent ? 'hsla(170, 75%, 55%, 0.8)' : 'hsla(220, 85%, 65%, 0.8)';
        ctx.fill();
    }
}

function initAtomic() {
    cleanupThree();
    canvas.style.display = 'block';
    particles = Array.from({ length: 100 }, () => new AtomParticle());
}

function drawAtomic() {
    ctx.clearRect(0, 0, width, height);

    particles.forEach(p => {
        p.update();
        p.draw();
    });

    // Connections
    for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
            const dx = particles[i].x - particles[j].x;
            const dy = particles[i].y - particles[j].y;
            const dist = Math.sqrt(dx * dx + dy * dy);

            if (dist < 180) {
                ctx.strokeStyle = `rgba(100, 149, 237, ${1 - dist / 180})`;
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(particles[i].x, particles[i].y);
                ctx.lineTo(particles[j].x, particles[j].y);
                ctx.stroke();
            }
        }
    }
}

// ==========================================
// Theme 3: 3D HEA Crystal Lattice (Three.js)
// ==========================================
function initMolecule() {
    canvas.style.display = 'none';

    if (!renderer) {
        renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
        renderer.setSize(width, height);
        renderer.domElement.id = 'three-canvas';
        renderer.domElement.style.position = 'fixed';
        renderer.domElement.style.top = '0';
        renderer.domElement.style.left = '0';
        renderer.domElement.style.zIndex = '-1';
        // Enable shadows for realism
        renderer.shadowMap.enabled = true;
        renderer.physicallyCorrectLights = true;
        document.body.appendChild(renderer.domElement);

        scene = new THREE.Scene();

        // Camera setup
        camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
        camera.position.z = 25;
        camera.position.y = 5;

        // Premium Lighting
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
        scene.add(ambientLight);

        const dirLight = new THREE.DirectionalLight(0xffffff, 2);
        dirLight.position.set(10, 15, 10);
        dirLight.castShadow = true;
        scene.add(dirLight);

        const blueLight = new THREE.PointLight(0x3b82f6, 5, 50);
        blueLight.position.set(-10, -5, 5);
        scene.add(blueLight);

        // HEA Crystal Structure (FCC-like grid)
        moleculeGroup = new THREE.Group();

        const atomGeo = new THREE.SphereGeometry(0.8, 32, 32);

        // Accurate colors for HEA elements
        const colors = [
            0xc88060, // Cu (Copper)
            0xa0a0a0, // Fe (Iron) - silvery
            0xd0d0d0, // Ni (Nickel) - bright silver
            0x808090, // Co (Cobalt) - bluish grey
            0x8a9ba8  // Cr (Chromium) - steel grey
        ];

        // Create 4x4x4 Lattice
        const gridSize = 3;
        const spacing = 2.5;
        const offset = (gridSize * spacing) / 2;

        for (let x = 0; x <= gridSize; x++) {
            for (let y = 0; y <= gridSize; y++) {
                for (let z = 0; z <= gridSize; z++) {
                    const color = colors[Math.floor(Math.random() * colors.length)];

                    const material = new THREE.MeshPhysicalMaterial({
                        color: color,
                        metalness: 0.9,
                        roughness: 0.2,
                        clearcoat: 1.0,
                        clearcoatRoughness: 0.1,
                    });

                    const atom = new THREE.Mesh(atomGeo, material);
                    atom.position.set(
                        x * spacing - offset + (Math.random() * 0.2),
                        y * spacing - offset + (Math.random() * 0.2),
                        z * spacing - offset + (Math.random() * 0.2)
                    );
                    atom.castShadow = true;
                    atom.receiveShadow = true;
                    moleculeGroup.add(atom);

                    // Add bonds to neighbors (simplified)
                    if (x < gridSize) createBond(atom.position, new THREE.Vector3((x + 1) * spacing - offset, atom.position.y, atom.position.z));
                    if (y < gridSize) createBond(atom.position, new THREE.Vector3(atom.position.x, (y + 1) * spacing - offset, atom.position.z));
                    if (z < gridSize) createBond(atom.position, new THREE.Vector3(atom.position.x, atom.position.y, (z + 1) * spacing - offset));
                }
            }
        }

        scene.add(moleculeGroup);
    } else {
        renderer.domElement.style.display = 'block';
    }
}

function createBond(p1, p2) {
    const dist = p1.distanceTo(p2);
    const cylinderGeo = new THREE.CylinderGeometry(0.1, 0.1, dist, 12);
    const bondMat = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.1
    });

    const bond = new THREE.Mesh(cylinderGeo, bondMat);

    // Position and Rotation
    const pos = p1.clone().lerp(p2, 0.5);
    bond.position.copy(pos);
    bond.lookAt(p2);
    bond.rotateX(Math.PI / 2);

    moleculeGroup.add(bond);
}

function cleanupThree() {
    if (renderer) {
        renderer.domElement.style.display = 'none';
        // Optional: dispose geometries/materials if needed for memory, 
        // but for toggle preview we might want to keep them warm.
    }
}

function drawMolecule() {
    if (moleculeGroup) {
        moleculeGroup.rotation.y += 0.003;
        moleculeGroup.rotation.x += 0.001;
        moleculeGroup.rotation.z += 0.0005;
    }
    renderer.render(scene, camera);
}

// ==========================================
// Controller
// ==========================================
function animate() {
    if (currentTheme === 'atomic') drawAtomic();
    else if (currentTheme === 'molecule') drawMolecule();

    animationId = requestAnimationFrame(animate);
}

function setTheme(theme) {
    currentTheme = theme;
    cancelAnimationFrame(animationId);

    // UI Update
    document.querySelectorAll('.preview-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelector(`button[onclick="setTheme('${theme}')"]`).classList.add('active');

    const title = document.getElementById('current-theme-name');
    const desc = document.getElementById('current-theme-desc');

    if (theme === 'atomic') {
        initAtomic();
        title.innerText = 'Theme: Atomic Network';
        desc.innerText = 'Simulating atomic bonds and nodes in a material structure.';
    } else if (theme === 'molecule') {
        initMolecule();
        title.innerText = 'Theme: HEA Crystal Lattice';
        desc.innerText = 'Realistic 3D crystal structure of a High Entropy Alloy (Cu-Fe-Ni-Co-Cr).';
    }

    animate(); // Restart loop
}

// Auto-start
setTheme('atomic');
