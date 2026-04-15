const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("InsuranceAuditTrail", function () {
  let contract;
  let admin, insurer, assessor, other;

  beforeEach(async function () {
    [admin, insurer, assessor, other] = await ethers.getSigners();

    const ContractFactory = await ethers.getContractFactory("InsuranceAuditTrail");
    contract = await ContractFactory.deploy(
      admin.address,
      insurer.address,
      assessor.address
    );

    await contract.waitForDeployment();
  });

  it("should deploy successfully", async function () {
    expect(await contract.getAddress()).to.not.equal(ethers.ZeroAddress);
  });

  it("should allow assessor to submit a claim", async function () {
    await contract.connect(assessor).submitClaim(
      "CLM-2026-001",
      "abc123hash",
      "03-severe",
      8234
    );

    const result = await contract.getClaim("CLM-2026-001");
    expect(result[0]).to.equal(true);              // exists
    expect(result[1]).to.equal("CLM-2026-001");   // claimId
    expect(result[2]).to.equal("abc123hash");     // imageHash
    expect(result[3]).to.equal("03-severe");      // predictedClass
    expect(result[4]).to.equal(8234);             // confidenceBps
  });

  it("should reject non-assessor claim submission", async function () {
    await expect(
      contract.connect(other).submitClaim(
        "CLM-2026-002",
        "hash999",
        "01-minor",
        7500
      )
    ).to.be.reverted;
  });

  it("should allow insurer to update claim status", async function () {
    await contract.connect(assessor).submitClaim(
      "CLM-2026-003",
      "hash456",
      "02-moderate",
      7100
    );

    await contract.connect(insurer).updateClaimStatus(
      "CLM-2026-003",
      2 // Approved
    );

    const result = await contract.getClaim("CLM-2026-003");
    expect(result[5]).to.equal(2); // status = Approved
  });

  it("should verify image hash correctly", async function () {
    await contract.connect(assessor).submitClaim(
      "CLM-2026-004",
      "correctHash",
      "01-minor",
      6500
    );

    expect(await contract.verifyImageHash("CLM-2026-004", "correctHash")).to.equal(true);
    expect(await contract.verifyImageHash("CLM-2026-004", "wrongHash")).to.equal(false);
  });
});