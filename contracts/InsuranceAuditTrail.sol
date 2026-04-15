// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/access/AccessControl.sol";
import "@openzeppelin/contracts/utils/Pausable.sol";

contract InsuranceAuditTrail is AccessControl, Pausable {
    bytes32 public constant INSURER_ROLE = keccak256("INSURER_ROLE");
    bytes32 public constant ASSESSOR_ROLE = keccak256("ASSESSOR_ROLE");

    enum ClaimStatus {
        Submitted,
        Assessed,
        Approved,
        Rejected
    }

    struct ClaimRecord {
        bool exists;
        string claimId;
        string imageHash;
        string predictedClass;   // e.g. 01-minor / 02-moderate / 03-severe
        uint16 confidenceBps;    // e.g. 8234 = 82.34%
        ClaimStatus status;
        uint256 createdAt;
        uint256 updatedAt;
        address submittedBy;
        address updatedBy;
    }

    mapping(bytes32 => ClaimRecord) private claims;

    event ClaimSubmitted(
        bytes32 indexed claimKey,
        string claimId,
        string imageHash,
        string predictedClass,
        uint16 confidenceBps,
        address indexed submittedBy,
        uint256 createdAt
    );

    event ClaimStatusUpdated(
        bytes32 indexed claimKey,
        string claimId,
        ClaimStatus oldStatus,
        ClaimStatus newStatus,
        address indexed updatedBy,
        uint256 updatedAt
    );

    constructor(address admin, address insurer, address assessor) {
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
        _grantRole(INSURER_ROLE, insurer);
        _grantRole(ASSESSOR_ROLE, assessor);
    }

    function submitClaim(
        string calldata claimId,
        string calldata imageHash,
        string calldata predictedClass,
        uint16 confidenceBps
    ) external whenNotPaused onlyRole(ASSESSOR_ROLE) {
        require(bytes(claimId).length > 0, "Empty claimId");
        require(bytes(imageHash).length > 0, "Empty imageHash");
        require(bytes(predictedClass).length > 0, "Empty predictedClass");
        require(confidenceBps <= 10000, "Invalid confidence");

        bytes32 key = keccak256(abi.encodePacked(claimId));
        require(!claims[key].exists, "Claim already exists");

        claims[key] = ClaimRecord({
            exists: true,
            claimId: claimId,
            imageHash: imageHash,
            predictedClass: predictedClass,
            confidenceBps: confidenceBps,
            status: ClaimStatus.Submitted,
            createdAt: block.timestamp,
            updatedAt: block.timestamp,
            submittedBy: msg.sender,
            updatedBy: msg.sender
        });

        emit ClaimSubmitted(
            key,
            claimId,
            imageHash,
            predictedClass,
            confidenceBps,
            msg.sender,
            block.timestamp
        );
    }

    function updateClaimStatus(
        string calldata claimId,
        ClaimStatus newStatus
    ) external whenNotPaused onlyRole(INSURER_ROLE) {
        bytes32 key = keccak256(abi.encodePacked(claimId));
        require(claims[key].exists, "Claim not found");

        ClaimStatus oldStatus = claims[key].status;
        claims[key].status = newStatus;
        claims[key].updatedAt = block.timestamp;
        claims[key].updatedBy = msg.sender;

        emit ClaimStatusUpdated(
            key,
            claimId,
            oldStatus,
            newStatus,
            msg.sender,
            block.timestamp
        );
    }

    function getClaim(
        string calldata claimId
    )
        external
        view
        returns (
            bool exists,
            string memory outClaimId,
            string memory outImageHash,
            string memory outPredictedClass,
            uint16 outConfidenceBps,
            ClaimStatus outStatus,
            uint256 outCreatedAt,
            uint256 outUpdatedAt,
            address outSubmittedBy,
            address outUpdatedBy
        )
    {
        bytes32 key = keccak256(abi.encodePacked(claimId));
        ClaimRecord memory c = claims[key];

        return (
            c.exists,
            c.claimId,
            c.imageHash,
            c.predictedClass,
            c.confidenceBps,
            c.status,
            c.createdAt,
            c.updatedAt,
            c.submittedBy,
            c.updatedBy
        );
    }

    function verifyImageHash(
        string calldata claimId,
        string calldata imageHash
    ) external view returns (bool) {
        bytes32 key = keccak256(abi.encodePacked(claimId));
        require(claims[key].exists, "Claim not found");

        return keccak256(bytes(claims[key].imageHash)) == keccak256(bytes(imageHash));
    }

    function claimExists(
        string calldata claimId
    ) external view returns (bool) {
        bytes32 key = keccak256(abi.encodePacked(claimId));
        return claims[key].exists;
    }

    function pause() external onlyRole(DEFAULT_ADMIN_ROLE) {
        _pause();
    }

    function unpause() external onlyRole(DEFAULT_ADMIN_ROLE) {
        _unpause();
    }
}