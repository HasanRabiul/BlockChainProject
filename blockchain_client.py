import os
from dataclasses import dataclass
from typing import Any, Dict, Tuple

from dotenv import load_dotenv
from web3 import Web3

load_dotenv()


@dataclass
class BlockchainConfig:
    rpc_url: str
    private_key: str
    contract_address: str
    chain_id: int


# =========================================================
# SMART CONTRACT ABI
# Must match your deployed InsuranceAuditTrail contract
# =========================================================
CONTRACT_ABI = [
    {
        "inputs": [
            {"internalType": "address", "name": "admin", "type": "address"},
            {"internalType": "address", "name": "insurer", "type": "address"},
            {"internalType": "address", "name": "assessor", "type": "address"}
        ],
        "stateMutability": "nonpayable",
        "type": "constructor"
    },
    {
        "inputs": [
            {"internalType": "string", "name": "claimId", "type": "string"},
            {"internalType": "string", "name": "imageHash", "type": "string"},
            {"internalType": "string", "name": "predictedClass", "type": "string"},
            {"internalType": "uint16", "name": "confidenceBps", "type": "uint16"}
        ],
        "name": "submitClaim",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function"
    },
    {
        "inputs": [
            {"internalType": "string", "name": "claimId", "type": "string"},
            {"internalType": "uint8", "name": "newStatus", "type": "uint8"}
        ],
        "name": "updateClaimStatus",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function"
    },
    {
        "inputs": [{"internalType": "string", "name": "claimId", "type": "string"}],
        "name": "getClaim",
        "outputs": [
            {"internalType": "bool", "name": "exists", "type": "bool"},
            {"internalType": "string", "name": "outClaimId", "type": "string"},
            {"internalType": "string", "name": "outImageHash", "type": "string"},
            {"internalType": "string", "name": "outPredictedClass", "type": "string"},
            {"internalType": "uint16", "name": "outConfidenceBps", "type": "uint16"},
            {"internalType": "uint8", "name": "outStatus", "type": "uint8"},
            {"internalType": "uint256", "name": "outCreatedAt", "type": "uint256"},
            {"internalType": "uint256", "name": "outUpdatedAt", "type": "uint256"},
            {"internalType": "address", "name": "outSubmittedBy", "type": "address"},
            {"internalType": "address", "name": "outUpdatedBy", "type": "address"}
        ],
        "stateMutability": "view",
        "type": "function"
    },
    {
        "inputs": [
            {"internalType": "string", "name": "claimId", "type": "string"},
            {"internalType": "string", "name": "imageHash", "type": "string"}
        ],
        "name": "verifyImageHash",
        "outputs": [{"internalType": "bool", "name": "", "type": "bool"}],
        "stateMutability": "view",
        "type": "function"
    },
    {
        "inputs": [{"internalType": "string", "name": "claimId", "type": "string"}],
        "name": "claimExists",
        "outputs": [{"internalType": "bool", "name": "", "type": "bool"}],
        "stateMutability": "view",
        "type": "function"
    }
]


# =========================================================
# LOAD CONFIG FROM .env
# =========================================================
def load_config() -> BlockchainConfig:
    rpc_url = os.getenv("SEPOLIA_RPC_URL", "").strip()
    private_key = os.getenv("PRIVATE_KEY", "").strip()
    contract_address = os.getenv("CONTRACT_ADDRESS", "").strip()
    chain_id_raw = os.getenv("CHAIN_ID", "11155111").strip()

    if not rpc_url:
        raise ValueError("Missing SEPOLIA_RPC_URL in .env")

    if not private_key:
        raise ValueError("Missing PRIVATE_KEY in .env")

    if not contract_address:
        raise ValueError("Missing CONTRACT_ADDRESS in .env")

    try:
        chain_id = int(chain_id_raw)
    except ValueError as e:
        raise ValueError("CHAIN_ID must be an integer") from e

    return BlockchainConfig(
        rpc_url=rpc_url,
        private_key=private_key,
        contract_address=contract_address,
        chain_id=chain_id
    )


# =========================================================
# BLOCKCHAIN CLIENT
# =========================================================
class InsuranceAuditClient:
    def __init__(self, config: BlockchainConfig):
        self.config = config
        self.w3 = Web3(Web3.HTTPProvider(config.rpc_url))

        if not self.w3.is_connected():
            raise ConnectionError("Failed to connect to blockchain RPC")

        self.account = self.w3.eth.account.from_key(config.private_key)
        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(config.contract_address),
            abi=CONTRACT_ABI
        )

    # -----------------------------------------------------
    # INTERNAL TX BUILDER
    # -----------------------------------------------------
    def _build_base_tx(self) -> Dict[str, Any]:
        nonce = self.w3.eth.get_transaction_count(self.account.address)

        latest_block = self.w3.eth.get_block("latest")
        base_fee = latest_block.get("baseFeePerGas", self.w3.eth.gas_price)

        max_priority_fee = self.w3.to_wei(2, "gwei")
        max_fee = base_fee + (max_priority_fee * 2)

        return {
            "from": self.account.address,
            "nonce": nonce,
            "chainId": self.config.chain_id,
            "maxPriorityFeePerGas": max_priority_fee,
            "maxFeePerGas": max_fee,
        }

    def _sign_send_wait(self, tx: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        gas_estimate = self.w3.eth.estimate_gas(tx)
        tx["gas"] = int(gas_estimate * 1.2)

        signed_tx = self.w3.eth.account.sign_transaction(tx, self.config.private_key)
        tx_hash = self.w3.eth.send_raw_transaction(signed_tx.raw_transaction)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)

        return tx_hash.hex(), dict(receipt)

    # -----------------------------------------------------
    # WRITE FUNCTIONS
    # -----------------------------------------------------
    def submit_claim(
        self,
        claim_id: str,
        image_hash: str,
        predicted_class: str,
        confidence_bps: int,
    ) -> Tuple[str, Dict[str, Any]]:
        if not claim_id.strip():
            raise ValueError("claim_id cannot be empty")
        if not image_hash.strip():
            raise ValueError("image_hash cannot be empty")
        if not predicted_class.strip():
            raise ValueError("predicted_class cannot be empty")
        if confidence_bps < 0 or confidence_bps > 10000:
            raise ValueError("confidence_bps must be between 0 and 10000")

        tx = self.contract.functions.submitClaim(
            claim_id.strip(),
            image_hash.strip(),
            predicted_class.strip(),
            int(confidence_bps)
        ).build_transaction(self._build_base_tx())

        return self._sign_send_wait(tx)

    def update_claim_status(
        self,
        claim_id: str,
        new_status: int
    ) -> Tuple[str, Dict[str, Any]]:
        if not claim_id.strip():
            raise ValueError("claim_id cannot be empty")
        if new_status not in [0, 1, 2, 3]:
            raise ValueError("new_status must be 0, 1, 2, or 3")

        tx = self.contract.functions.updateClaimStatus(
            claim_id.strip(),
            int(new_status)
        ).build_transaction(self._build_base_tx())

        return self._sign_send_wait(tx)

    # -----------------------------------------------------
    # READ FUNCTIONS
    # -----------------------------------------------------
    def get_claim(self, claim_id: str):
        if not claim_id.strip():
            raise ValueError("claim_id cannot be empty")
        return self.contract.functions.getClaim(claim_id.strip()).call()

    def verify_image_hash(self, claim_id: str, image_hash: str) -> bool:
        if not claim_id.strip():
            raise ValueError("claim_id cannot be empty")
        if not image_hash.strip():
            raise ValueError("image_hash cannot be empty")

        return self.contract.functions.verifyImageHash(
            claim_id.strip(),
            image_hash.strip()
        ).call()

    def claim_exists(self, claim_id: str) -> bool:
        if not claim_id.strip():
            raise ValueError("claim_id cannot be empty")
        return self.contract.functions.claimExists(claim_id.strip()).call()

    # -----------------------------------------------------
    # HELPER: FORMAT CLAIM FOR UI
    # -----------------------------------------------------
    def get_claim_as_dict(self, claim_id: str) -> Dict[str, Any]:
        claim_data = self.get_claim(claim_id)

        status_map = {
            0: "Submitted",
            1: "Assessed",
            2: "Approved",
            3: "Rejected"
        }

        return {
            "exists": bool(claim_data[0]),
            "claimId": claim_data[1],
            "imageHash": claim_data[2],
            "predictedClass": claim_data[3],
            "confidenceBps": int(claim_data[4]),
            "statusValue": int(claim_data[5]),
            "statusLabel": status_map.get(int(claim_data[5]), f"Unknown ({claim_data[5]})"),
            "createdAt": int(claim_data[6]),
            "updatedAt": int(claim_data[7]),
            "submittedBy": claim_data[8],
            "updatedBy": claim_data[9],
        }