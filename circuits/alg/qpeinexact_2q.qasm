OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
qreg psi[1];
h q[0];
x psi[0];
cp(pi/2) psi[0],q[0];
h q[0];