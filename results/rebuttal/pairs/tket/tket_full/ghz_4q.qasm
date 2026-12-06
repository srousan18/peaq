OPENQASM 2.0;
include "qelib1.inc";

qreg q[4];
rz(0.5*pi) q[3];
sx q[3];
rz(0.5*pi) q[3];
cx q[3],q[2];
cx q[2],q[1];
cx q[1],q[0];
