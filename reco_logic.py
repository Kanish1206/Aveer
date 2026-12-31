        "Trade/Legal name",
        "Invoice Date",
        "2B Month (2B)",
        "3B Month (2B)",
        "2B Month (Pur)",
        "3B Month (Pur)",
        "Integrated Tax(₹)",
        "Central Tax(₹)",
        "State/UT Tax(₹)",
        "Taxable Value (₹)",
        "Invoice Value(₹)",
        "FI Document Number",
        "Reference Document No.",
        "Vendor/Customer GSTIN",
        "Vendor/Customer Name",
        "Document Date",
        "IGST(Cr)",
        "CGST(Cr)",
        "SGST(Cr)",
        "Taxable Amount",
        "Total",
        "IGST Diff",
        "CGST Diff",
        "SGST Diff",
        "Match_Status",
        "Fuzzy Score",
    ]

    # Keep only columns that exist (avoids errors)
    priority_cols = [col for col in priority_cols if col in merged.columns]
    merged = merged[priority_cols + [col for col in merged.columns if col not in priority_cols]]
    
    return merged
