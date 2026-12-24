#Requires -Version 5.1

<#
.SYNOPSIS
Self-contained helper to store a CatDeskDetector Pushover application token and user key
in Windows Credential Manager.

Reads secrets via hidden console input (or -FromStdin) so tokens never appear in
command-line arguments, files, logs, or shell history.
#>
[CmdletBinding()]
param(
    [string] $TargetName = 'CatDeskDetector.Pushover',
    [string] $SourceUserKeyTarget = '',
    [switch] $FromStdin
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not ([System.Management.Automation.PSTypeName]'CatDeskDetector.CredentialNative').Type) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

namespace CatDeskDetector
{
    public static class CredentialNative
    {
        private const UInt32 CredentialTypeGeneric = 1;
        private const UInt32 CredentialPersistLocalMachine = 2;
        private const Int32 ErrorNotFound = 1168;

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct Credential
        {
            public UInt32 Flags;
            public UInt32 Type;
            [MarshalAs(UnmanagedType.LPWStr)] public string TargetName;
            [MarshalAs(UnmanagedType.LPWStr)] public string Comment;
            public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
            public UInt32 CredentialBlobSize;
            public IntPtr CredentialBlob;
            public UInt32 Persist;
            public UInt32 AttributeCount;
            public IntPtr Attributes;
            [MarshalAs(UnmanagedType.LPWStr)] public string TargetAlias;
            [MarshalAs(UnmanagedType.LPWStr)] public string UserName;
        }

        [DllImport("Advapi32.dll", EntryPoint = "CredWriteW", CharSet = CharSet.Unicode, SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool CredWrite([In] ref Credential credential, UInt32 flags);

        [DllImport("Advapi32.dll", EntryPoint = "CredReadW", CharSet = CharSet.Unicode, SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool CredRead(string target, UInt32 type, UInt32 reservedFlag, out IntPtr credentialPointer);

        [DllImport("Advapi32.dll", SetLastError = false)]
        private static extern void CredFree(IntPtr buffer);

        public static void WriteGeneric(string target, string userName, string secret)
        {
            byte[] secretBytes = Encoding.Unicode.GetBytes(secret);
            if (secretBytes.Length > 2560)
            {
                Array.Clear(secretBytes, 0, secretBytes.Length);
                throw new ArgumentException("Credential payload exceeds Windows generic credential limit.");
            }
            GCHandle pinned = default(GCHandle);
            try
            {
                pinned = GCHandle.Alloc(secretBytes, GCHandleType.Pinned);
                Credential cred = new Credential
                {
                    Type = CredentialTypeGeneric,
                    TargetName = target,
                    Comment = "Pushover credentials for CatDeskDetector",
                    CredentialBlobSize = (UInt32)secretBytes.Length,
                    CredentialBlob = pinned.AddrOfPinnedObject(),
                    Persist = CredentialPersistLocalMachine,
                    UserName = userName
                };
                if (!CredWrite(ref cred, 0))
                {
                    throw new Win32Exception(Marshal.GetLastWin32Error(), "CredWriteW rejected the Pushover credential.");
                }
            }
            finally
            {
                Array.Clear(secretBytes, 0, secretBytes.Length);
                if (pinned.IsAllocated) { pinned.Free(); }
            }
        }

        public static string ReadGeneric(string target)
        {
            IntPtr ptr;
            if (!CredRead(target, CredentialTypeGeneric, 0, out ptr))
            {
                int err = Marshal.GetLastWin32Error();
                if (err == ErrorNotFound) { return null; }
                throw new Win32Exception(err, "CredReadW failed.");
            }
            try
            {
                Credential cred = (Credential)Marshal.PtrToStructure(ptr, typeof(Credential));
                byte[] bytes = new byte[cred.CredentialBlobSize];
                try
                {
                    if (bytes.Length > 0) { Marshal.Copy(cred.CredentialBlob, bytes, 0, bytes.Length); }
                    return Encoding.Unicode.GetString(bytes);
                }
                finally { Array.Clear(bytes, 0, bytes.Length); }
            }
            finally { CredFree(ptr); }
        }
    }
}
'@
}

function Assert-PushoverId {
    param([Parameter(Mandatory)][string]$Value, [Parameter(Mandatory)][string]$Label)
    if ($Value -notmatch '^[A-Za-z0-9]{30}$') {
        throw "$Label must be exactly 30 ASCII letters or digits."
    }
}

function ConvertTo-PlainTextSecure {
    param([Parameter(Mandatory)][Security.SecureString]$SecureValue)
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($SecureValue)
    try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}

$userKey = $null
$appToken = $null
try {
    $sourceRaw = if ($SourceUserKeyTarget) { [CatDeskDetector.CredentialNative]::ReadGeneric($SourceUserKeyTarget) } else { $null }
    if ($null -ne $sourceRaw) {
        $sourceCred = $sourceRaw | ConvertFrom-Json
        $userKey = [string]$sourceCred.userKey
    }
    elseif (-not $FromStdin) {
        $secUser = Read-Host 'Pushover user key' -AsSecureString
        $userKey = ConvertTo-PlainTextSecure -SecureValue $secUser
    }
    else {
        throw "Source Pushover credential '$SourceUserKeyTarget' not found in Windows Credential Manager."
    }
    Assert-PushoverId -Value $userKey -Label 'Pushover user key'

    if ($FromStdin) {
        $raw = [Console]::In.ReadToEnd()
        $appToken = if ($null -eq $raw) { '' } else { $raw.Trim() }
    }
    else {
        $secTok = Read-Host 'CatDeskDetector Pushover application API token' -AsSecureString
        $appToken = ConvertTo-PlainTextSecure -SecureValue $secTok
    }
    Assert-PushoverId -Value $appToken -Label 'CatDeskDetector application token'

    $response = Invoke-RestMethod `
        -Uri 'https://api.pushover.net/1/users/validate.json' `
        -Method Post `
        -ContentType 'application/x-www-form-urlencoded' `
        -Body @{ token = $appToken; user = $userKey }

    if ([int]$response.status -ne 1) {
        throw 'Pushover rejected the application token / user key pair.'
    }

    $payload = [ordered]@{
        version          = 1
        userKey          = $userKey
        applicationToken = $appToken
    } | ConvertTo-Json -Compress

    [CatDeskDetector.CredentialNative]::WriteGeneric(
        $TargetName,
        'CatDeskDetector Pushover',
        $payload
    )

    Write-Host "Validated and stored Pushover credential under target '$TargetName'." -ForegroundColor Green
}
finally {
    $userKey = $null
    $appToken = $null
}
