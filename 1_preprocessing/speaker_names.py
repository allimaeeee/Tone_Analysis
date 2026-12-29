"""
One name per character, for the speaker column. The paper's idea (Cuesta-Lazaro et al. 2022, ACL, section 4.2.2) is to
cluster a character's name variants; with one series we can list them by hand, which avoids merging relatives.
"Crouch" (father or son) and "Longbottom" are ambiguous and left alone.
"""
import re

# Tom Riddle is kept apart from Voldemort. "Moody" includes the impostor in Goblet of Fire, as both tellings name him Moody.
SAME_PERSON = {
    "McGonagall": ["Professor McGonagall", "Professor Mcgonagall"], "Lupin": ["Professor Lupin"],
    "Umbridge": ["Professor Umbridge"], "Dumbledore": ["Professor Dumbledore", "Albus Dumbledore", "Albus"],
    "Sirius": ["Sirius Black", "Black"], "Draco": ["Malfoy", "Draco Malfoy", "Dracoo"],
    "Lucius": ["Lucius Malfoy", "Mr. Malfoy", "Lucious Malfoy"], "Moody": ["Mad-Eye Moody", "Mad-Eye"],
    "Mr. Weasley": ["Mr Weasley", "Arthur Weasley", "Arthur"], "Mrs. Weasley": ["Mrs Weasley"],
    "Vernon": ["Uncle Vernon", "Vernon Dursley", "Mr. Dursley", "Uncle . Vernon"], "Fudge": ["Cornelius Fudge"],
    "Voldemort": ["Voldemont", "Voldehort"], "Lockhart": ["Gilderoy Lockhart"], "Bellatrix": ["Bella"],
    "Snape": ["Young Snape", "Professor Snape", "Severus Snape"], "Hagrid": ["Young Hagrid"], "Slughorn": ["Professor Slughorn"],
    "Harry": ["Older Harry", "Harry Potter", "Albert Runcorn/Harry"], "Hermione": ["Older Hermione", "Hermione Granger", "Mafalda Hopkirk/Hermione"],
    "Ron": ["Row", "Sron", "Is Ron", "Reg Cattermole/Ron"], "Fred": ["Fred Weasley"], "George": ["George Weasley"],
    "Luna": ["Luna Lovegood"], "Neville": ["Neville Longbottom"],
}

# more name variants, mostly a full name or title for a character the books usually call by one name
for name, aliases in {
    "Riddle": ["Tom Riddle"], "McGonagall": ["McGonogall"], "Trelawney": ["Professor Trelawney"],
    "Sprout": ["Professor Sprout", "Madam Sprout"], "Flitwick": ["Professor Flitwick"], "Binns": ["Professor Binns"],
    "Tofty": ["Professor Tofty"], "Marchbanks": ["Professor Marchbanks"], "Karkaroff": ["Professor Karkaroff"],
    "Quirrell": ["Professor Quirrell"], "Petunia": ["Aunt Petunia", "Mrs. Dursley", "Aunt. Petunia"],
    "Moaning Myrtle": ["Myrtle"], "Nearly Headless Nick": ["Nick", "Nearly Headless", "Nearly-Headless Nick"],
    "Xenophilius": ["Xenophilius Lovegood", "Mr. Lovegood"], "Ollivander": ["Mr. Ollivander"], "Borgin": ["Mr. Borgin"],
    "Mr. Diggory": ["Amos Diggory", "Amos"], "Cedric": ["Cedric Diggory"], "Bagman": ["Ludo Bagman", "Ludo"],
    "Wood": ["Oliver Wood"], "Dean": ["Dean Thomas"], "Seamus": ["Seamus Finnigan"], "Lee": ["Lee Jordan"],
    "Angelina": ["Angelina Johnson"], "Alicia": ["Alicia Spinnet"], "Katie": ["Katie Bell"], "Pansy": ["Pansy Parkinson"],
    "Lavender": ["Lavender Brown"], "Parvati": ["Parvati Patil"], "Colin": ["Colin Creevey"], "Ernie": ["Ernie Macmillan"],
    "Zacharias": ["Zacharias Smith"], "Rita Skeeter": ["Rita"], "Stan": ["Stan Shunpike", "Ern Stan"],
    "Kingsley": ["Kingsley Shacklebolt", "Shacklebolt"], "Percy": ["Percy Weasley"], "Fleur": ["Fleur Delacour"],
    "Narcissa": ["Narcissa Malfoy"], "Greyback": ["Fenrir Greyback", "Fenrir"], "Diggle": ["Dedalus Diggle", "Dedalus"],
    "Muriel": ["Auntie Muriel"], "Mrs. Figg": ["Figg"], "Madam Hooch": ["Madame Hooch", "Hooch"],
    "Phineas Nigellus": ["Phineas"], "Romilda": ["Romilda Vane"], "Twycross": ["Wilkie Twycross"],
}.items():
    SAME_PERSON[name] = SAME_PERSON.get(name, []) + aliases
PERSON = {alias: name for name, aliases in SAME_PERSON.items() for alias in aliases}
NOT_PEOPLE = {"Mr", "House"}


def canonical(name):
    """'Professor McGonagall' -> 'McGonagall', 'Ron’s' -> 'Ron'. None for an empty or meaningless name."""
    if not isinstance(name, str) or not name.strip():
        return None
    name = re.sub(r"[’']s$", "", name.strip())
    name = re.sub(r"^(?:Finally|Chaser) ", "", name)
    return None if name in NOT_PEOPLE else PERSON.get(name, name)
