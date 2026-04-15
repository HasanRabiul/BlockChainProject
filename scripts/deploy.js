const hre = require("hardhat");
require("dotenv").config();

async function main() {
  const [deployer] = await hre.ethers.getSigners();

  console.log("Deploying contract with account:", deployer.address);

  // Use env addresses if provided, otherwise use deployer for all roles
  const adminAddress = process.env.ADMIN_ADDRESS || deployer.address;
  const insurerAddress = process.env.INSURER_ADDRESS || deployer.address;
  const assessorAddress = process.env.ASSESSOR_ADDRESS || deployer.address;

  console.log("Admin role address:", adminAddress);
  console.log("Insurer role address:", insurerAddress);
  console.log("Assessor role address:", assessorAddress);

  const ContractFactory = await hre.ethers.getContractFactory("InsuranceAuditTrail");

  const contract = await ContractFactory.deploy(
    adminAddress,
    insurerAddress,
    assessorAddress
  );

  await contract.waitForDeployment();

  const contractAddress = await contract.getAddress();
  console.log("InsuranceAuditTrail deployed to:", contractAddress);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});